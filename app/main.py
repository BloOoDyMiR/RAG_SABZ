from __future__ import annotations

import json
import secrets
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import Depends, FastAPI, File, HTTPException, Request, Response, UploadFile
from fastapi.responses import FileResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from app.auth import (
    COOKIE,
    SWAGGER_KEY,
    admin_token,
    api_key_header,
    credentials_match,
    require_admin,
    require_api_key,
)
from app.config import settings
from app.db import (
    clear_history,
    delete_document,
    document_by_id,
    get_runtime,
    init_db,
    list_documents,
    list_messages,
    save_runtime,
    setting_value,
    store_setting,
)
from app.llm import LLMError
from app.service import CHAT_ID, chat, ingest_file, iter_chat_events, search

ROOT = Path(__file__).resolve().parent.parent
STATIC = ROOT / "static"
WEB_DIST = ROOT / "web" / "dist"

TAGS = [
    {
        "name": "documents",
        "description": "Add a new file. Replace and delete use the API key created on the admin page.",
    },
    {
        "name": "chat",
        "description": "Send only the new message. The server keeps the conversation and returns it.",
    },
    {
        "name": "settings",
        "description": "Read the answer settings. Saving them requires the API key from the admin page.",
    },
]


class DocumentOut(BaseModel):
    id: int
    filename: str
    chunks: int
    embedded: int
    warning: str | None = None
    skipped: bool = False
    replaced: bool = False


class RetrieveIn(BaseModel):
    query: str = Field(min_length=1, max_length=4000, examples=["کد داروخانه در ایجاد بیمه اجباری است؟"])
    k: int = Field(default=4, ge=1, le=8)


class HitOut(BaseModel):
    article_id: str
    title: str
    filename: str
    score: float
    excerpt: str


class ChatIn(BaseModel):
    message: str = Field(min_length=1, max_length=4000, examples=["کد داروخانه در ایجاد بیمه اجباری است؟"])


class MessageOut(BaseModel):
    id: int
    role: str
    content: str
    sources: list[HitOut]
    created_at: str


class ChatOut(BaseModel):
    answer: str
    sources: list[HitOut]
    query: str
    history: list[MessageOut]


class RuntimeOut(BaseModel):
    history_limit: int = Field(ge=1, le=30, description="Past messages included in the next answer.")
    top_k: int = Field(ge=1, le=8, description="Chunks retrieved for each question.")
    temperature: float = Field(ge=0, le=1, description="0 is steady. 1 varies more.")
    max_tokens: int = Field(ge=64, le=2000, description="Longest answer, in tokens.")
    lexical_weight: float = Field(ge=0, le=1, description="Share of the score that comes from keywords. The rest is embeddings.")


class LoginIn(BaseModel):
    username: str
    password: str


@asynccontextmanager
async def lifespan(_app: FastAPI):
    init_db(settings().db_path)
    yield


def _sse(payload: dict) -> str:
    return f"data: {json.dumps(payload, ensure_ascii=False)}\n\n"


def _documents() -> list[dict]:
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
                "replaced": False,
            }
        )
    return rows


def _access(request: Request, api_key: str | None = Depends(api_key_header)) -> None:
    require_api_key(request, api_key)


def _admin_only(request: Request) -> None:
    require_admin(request)


def create_app() -> FastAPI:
    app = FastAPI(
        title="RAG Sabz",
        summary="Upload a knowledge file, then ask. The server keeps one chat and sends that history back.",
        version="1.2.0",
        lifespan=lifespan,
        openapi_tags=TAGS,
    )

    @app.get("/api/health", tags=["settings"], summary="Check that the API key is set")
    def health() -> dict:
        current = settings()
        return {
            "ok": True,
            "has_api_key": bool(current.api_key),
            "embed_model": current.embed_model,
            "chat_model": current.chat_model,
            "documents": len(list_documents(current.db_path)),
        }

    @app.get("/api/documents", response_model=list[DocumentOut], tags=["documents"], summary="List indexed files")
    def documents() -> list[dict]:
        return _documents()

    @app.post(
        "/api/documents",
        response_model=DocumentOut,
        tags=["documents"],
        summary="Add one new file",
    )
    def upload(
        file: UploadFile = File(description="A .md, .txt, or .pdf file. An existing filename is rejected."),
    ) -> dict:
        data = file.file.read()
        try:
            return ingest_file(file.filename or "document.md", data)
        except ValueError as exc:
            status = 409 if "already stored" in str(exc) else 400
            raise HTTPException(status_code=status, detail=str(exc)) from exc

    @app.post(
        "/api/documents/{document_id}/replace",
        response_model=DocumentOut,
        tags=["documents"],
        summary="Replace one stored file",
        dependencies=[Depends(_access)],
    )
    def replace_document_file(
        document_id: int,
        file: UploadFile = File(description="The new .md, .txt, or .pdf file for this entry."),
    ) -> dict:
        if document_by_id(settings().db_path, document_id) is None:
            raise HTTPException(status_code=404, detail="Document not found.")
        data = file.file.read()
        try:
            return ingest_file(file.filename or "document.md", data, replace_id=document_id)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.delete(
        "/api/documents/{document_id}",
        tags=["documents"],
        summary="Remove one file",
        dependencies=[Depends(_access)],
    )
    def remove_document(document_id: int) -> dict:
        if not delete_document(settings().db_path, document_id):
            raise HTTPException(status_code=404, detail="Document not found.")
        return {"deleted": document_id}

    @app.post("/api/retrieve", response_model=list[HitOut], tags=["chat"], summary="Preview the chunks for a question")
    def retrieve(body: RetrieveIn) -> list[dict]:
        return search(body.query, body.k)

    @app.post("/api/chat", response_model=ChatOut, tags=["chat"], summary="Ask and receive the full answer plus history")
    def talk(body: ChatIn) -> dict:
        try:
            return chat(body.message)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        except LLMError as exc:
            raise HTTPException(status_code=502, detail=str(exc)) from exc

    @app.post("/api/chat/stream", tags=["chat"], summary="Ask and stream the answer")
    def talk_stream(body: ChatIn) -> StreamingResponse:
        """Events: meta (sources), token (text), done (answer and history)."""
        try:
            events = iter_chat_events(body.message)
            first = next(events)
        except StopIteration as exc:
            raise HTTPException(status_code=500, detail="The stream ended before it started.") from exc
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        except LLMError as exc:
            raise HTTPException(status_code=502, detail=str(exc)) from exc

        def generate():
            yield _sse(first)
            try:
                for event in events:
                    yield _sse(event)
            except LLMError as exc:
                yield _sse({"type": "error", "detail": str(exc)})

        return StreamingResponse(
            generate(),
            media_type="text/event-stream",
            headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
        )

    @app.get("/api/history", response_model=list[MessageOut], tags=["chat"], summary="Read the stored chat")
    def history() -> list[dict]:
        return list_messages(settings().db_path, CHAT_ID)

    @app.delete("/api/history", tags=["chat"], summary="Clear the stored chat")
    def forget() -> dict:
        clear_history(settings().db_path, CHAT_ID)
        return {"cleared": True}

    @app.get("/api/settings", response_model=RuntimeOut, tags=["settings"], summary="Read answer settings")
    def read_settings() -> dict:
        return get_runtime(settings().db_path)

    @app.put(
        "/api/settings",
        response_model=RuntimeOut,
        tags=["settings"],
        summary="Save answer settings",
        dependencies=[Depends(_access)],
    )
    def write_settings(body: RuntimeOut) -> dict:
        return save_runtime(settings().db_path, body.model_dump())

    @app.post("/api/admin/login", include_in_schema=False)
    def login(body: LoginIn, response: Response) -> dict:
        if not credentials_match(body.username, body.password):
            raise HTTPException(status_code=401, detail="The username or password is wrong.")
        response.set_cookie(
            COOKIE,
            admin_token(settings().admin_password),
            httponly=True,
            samesite="lax",
            max_age=60 * 60 * 12,
        )
        return {"ok": True}

    @app.post("/api/admin/logout", include_in_schema=False)
    def logout(response: Response) -> dict:
        response.delete_cookie(COOKIE)
        return {"ok": True}

    @app.get("/api/admin/session", include_in_schema=False)
    def admin_session(request: Request) -> dict:
        _admin_only(request)
        return {"ok": True}

    @app.get("/api/admin/key", include_in_schema=False)
    def read_key(request: Request) -> dict:
        _admin_only(request)
        return {"api_key": setting_value(settings().db_path, SWAGGER_KEY)}

    @app.post("/api/admin/key", include_in_schema=False)
    def create_key(request: Request) -> dict:
        _admin_only(request)
        token = secrets.token_urlsafe(32)
        store_setting(settings().db_path, SWAGGER_KEY, token)
        return {"api_key": token}

    @app.get("/admin", include_in_schema=False)
    def admin_page() -> FileResponse:
        return FileResponse(STATIC / "admin.html")

    index = WEB_DIST / "index.html"
    if index.exists():
        assets = WEB_DIST / "assets"
        if assets.exists():
            app.mount("/assets", StaticFiles(directory=assets), name="assets")

        @app.get("/", include_in_schema=False)
        def home() -> FileResponse:
            return FileResponse(index)
    else:
        app.mount("/static", StaticFiles(directory=STATIC), name="static")

        @app.get("/", include_in_schema=False)
        def home() -> FileResponse:
            return FileResponse(STATIC / "index.html")

    return app


app = create_app()
