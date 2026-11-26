from __future__ import annotations

from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from app.config import settings
from app.db import delete_document, delete_session, init_db, list_documents, list_messages, list_sessions
from app.llm import LLMError
from app.service import chat, ingest_file, search

STATIC = Path(__file__).resolve().parent.parent / "static"


class DocumentOut(BaseModel):
    id: int
    filename: str
    chunks: int
    embedded: int
    warning: str | None = None
    skipped: bool = False


class RetrieveIn(BaseModel):
    query: str = Field(min_length=1, max_length=4000)
    k: int = Field(default=4, ge=1, le=8)


class HitOut(BaseModel):
    article_id: str
    title: str
    filename: str
    score: float
    excerpt: str


class ChatIn(BaseModel):
    message: str = Field(min_length=1, max_length=4000)
    session_id: str | None = None


class ChatOut(BaseModel):
    session_id: str
    answer: str
    sources: list[HitOut]
    query: str


class SessionOut(BaseModel):
    id: str
    title: str
    created_at: str
    updated_at: str


class MessageOut(BaseModel):
    id: int
    role: str
    content: str
    sources: list[HitOut]
    created_at: str


@asynccontextmanager
async def lifespan(_app: FastAPI):
    init_db(settings().db_path)
    yield


def create_app() -> FastAPI:
    app = FastAPI(
        title="RAG Sabz",
        summary="Hybrid BM25 and GapGPT embedding search over uploaded Persian support documents.",
        version="1.0.0",
        lifespan=lifespan,
    )
    app.mount("/static", StaticFiles(directory=STATIC), name="static")

    @app.get("/api/health")
    def health() -> dict:
        current = settings()
        return {
            "ok": True,
            "has_api_key": bool(current.api_key),
            "embed_model": current.embed_model,
            "chat_model": current.chat_model,
            "documents": len(list_documents(current.db_path)),
        }

    @app.get("/api/documents", response_model=list[DocumentOut])
    def documents() -> list[dict]:
        rows = []
        for item in list_documents(settings().db_path):
            rows.append(
                {
                    "id": item["id"],
                    "filename": item["filename"],
                    "chunks": int(item["chunks"] or 0),
                    "embedded": int(item["embedded"] or 0),
                    "warning": None,
                    "skipped": False,
                }
            )
        return rows

    @app.post("/api/documents", response_model=list[DocumentOut])
    def upload(files: list[UploadFile] = File(...)) -> list[dict]:
        if not files:
            raise HTTPException(status_code=400, detail="Choose at least one file.")
        saved = []
        for upload_file in files:
            data = upload_file.file.read()
            try:
                saved.append(ingest_file(upload_file.filename or "document.md", data))
            except ValueError as exc:
                raise HTTPException(status_code=400, detail=str(exc)) from exc
        return saved

    @app.delete("/api/documents/{document_id}")
    def remove_document(document_id: int) -> dict:
        if not delete_document(settings().db_path, document_id):
            raise HTTPException(status_code=404, detail="Document not found.")
        return {"deleted": document_id}

    @app.post("/api/retrieve", response_model=list[HitOut])
    def retrieve(body: RetrieveIn) -> list[dict]:
        return search(body.query, body.k)

    @app.post("/api/chat", response_model=ChatOut)
    def talk(body: ChatIn) -> dict:
        try:
            return chat(body.message, body.session_id)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        except LLMError as exc:
            raise HTTPException(status_code=502, detail=str(exc)) from exc

    @app.get("/api/sessions", response_model=list[SessionOut])
    def sessions() -> list[dict]:
        return list_sessions(settings().db_path)

    @app.get("/api/sessions/{session_id}/messages", response_model=list[MessageOut])
    def messages(session_id: str) -> list[dict]:
        return list_messages(settings().db_path, session_id)

    @app.delete("/api/sessions/{session_id}")
    def remove_session(session_id: str) -> dict:
        if not delete_session(settings().db_path, session_id):
            raise HTTPException(status_code=404, detail="Session not found.")
        return {"deleted": session_id}

    @app.get("/", include_in_schema=False)
    def home() -> FileResponse:
        return FileResponse(STATIC / "index.html")

    return app


app = create_app()
