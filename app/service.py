from __future__ import annotations

import hashlib
import uuid
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from app.chunking import Draft, chunk_upload
from app.config import settings
from app.db import (
    add_message,
    create_session,
    document_by_filename,
    list_documents,
    load_chunks,
    recent_messages,
    replace_document,
    session_exists,
    touch_session,
)
from app.llm import LLMError, complete, embed_texts, stream_complete
from app.prompts import REWRITE_PROMPT, SYSTEM_PROMPT
from app.retrieve import hybrid_search
from app.textutil import normalize


def bm25_document(draft: Draft) -> str:
    title = normalize(draft.title)
    phrases = normalize(draft.search_phrases)
    body = normalize(draft.text)
    return "\n".join([title, title, title, phrases, phrases, phrases, body])


def ingest_file(filename: str, data: bytes) -> dict:
    current = settings()
    safe_name = Path(filename).name
    if not safe_name or safe_name in {".", ".."}:
        raise ValueError("The file name is not valid.")
    if len(data) > 20 * 1024 * 1024:
        raise ValueError("Files must be 20 MB or smaller.")
    digest = hashlib.sha256(data).hexdigest()
    existing = document_by_filename(current.db_path, safe_name)
    if existing is not None and existing["content_hash"] == digest and existing["embed_model"] == current.embed_model:
        stored = next(item for item in list_documents(current.db_path) if item["id"] == existing["id"])
        if stored["chunks"] and stored["embedded"] == stored["chunks"]:
            return {
                "id": existing["id"],
                "filename": safe_name,
                "chunks": stored["chunks"],
                "embedded": stored["embedded"],
                "warning": None,
                "skipped": True,
            }

    drafts = chunk_upload(safe_name, data)
    if not drafts:
        raise ValueError(f"No text could be read from {safe_name}.")

    warning = None
    vectors: list[list[float] | None]
    embed_model = current.embed_model
    try:
        vectors = embed_texts([normalize(draft.text) for draft in drafts])
    except LLMError as exc:
        vectors = [None] * len(drafts)
        embed_model = None
        warning = f"Keyword search is ready. Embeddings were not stored: {exc}"

    rows = []
    for draft, vector in zip(drafts, vectors):
        blob = dim = None
        if vector is not None:
            array = np.asarray(vector, dtype=np.float32)
            blob, dim = array.tobytes(), int(array.size)
        rows.append(
            {
                "article_id": draft.article_id,
                "title": draft.title,
                "search_phrases": draft.search_phrases,
                "text": draft.text,
                "bm25_text": bm25_document(draft),
                "embedding": blob,
                "embedding_dim": dim,
                "meta": draft.meta,
            }
        )
    document_id = replace_document(current.db_path, safe_name, digest, embed_model, rows)
    embedded = sum(vector is not None for vector in vectors)
    return {
        "id": document_id,
        "filename": safe_name,
        "chunks": len(rows),
        "embedded": embedded,
        "warning": warning,
        "skipped": False,
    }


def search(query: str, k: int | None = None) -> list[dict]:
    current = settings()
    chunks = load_chunks(current.db_path)
    vector = _query_vector(query)
    hits = hybrid_search(chunks, query, vector, k or current.top_k)
    return [_public_hit(hit) for hit in hits]


def _query_vector(query: str) -> np.ndarray | None:
    try:
        vectors = embed_texts([normalize(query)])
    except LLMError:
        return None
    if not vectors:
        return None
    return np.asarray(vectors[0], dtype=np.float32)


def _rewrite(question: str, prior: list[dict]) -> str:
    if not prior:
        return question
    messages = [
        {"role": "system", "content": REWRITE_PROMPT},
        *[{"role": item["role"], "content": item["content"]} for item in prior[-8:]],
        {"role": "user", "content": question},
    ]
    try:
        rewritten = complete(messages, temperature=0)
    except LLMError:
        return question
    return rewritten.strip().strip('"').strip("«»") or question


def _context_message(question: str, hits: list[dict]) -> str:
    if not hits:
        knowledge = "هیچ قطعه‌ای پیدا نشد."
    else:
        blocks = []
        for index, hit in enumerate(hits, start=1):
            meta = hit.get("meta") or {}
            runtime = meta.get("runtime_verified", "")
            status = f"runtime_verified: {runtime}" if runtime != "" else ""
            text = hit["text"][:3500]
            blocks.append(
                f"[{index}] شناسه: {hit['article_id']}\nعنوان: {hit['title']}\nفایل: {hit['filename']}\n{status}\n{text}"
            )
        knowledge = "\n\n".join(blocks)
    return f"دانش بازیابی‌شده:\n{knowledge}\n\nسؤال کاربر:\n{question}"


@dataclass
class Turn:
    session_id: str
    created: bool
    question: str
    query: str
    prompt: list[dict]
    hits: list[dict]


def begin_turn(message: str, session_id: str | None = None) -> Turn:
    current = settings()
    question = message.strip()
    if not question:
        raise ValueError("Message is empty.")
    if len(question) > 4000:
        raise ValueError("Message is too long.")

    created = False
    if session_id is None:
        session_id = uuid.uuid4().hex[:16]
        create_session(current.db_path, session_id, question[:48])
        created = True
    elif not session_exists(current.db_path, session_id):
        create_session(current.db_path, session_id, question[:48])
        created = True

    prior = [] if created else recent_messages(current.db_path, session_id, current.history_limit)
    add_message(current.db_path, session_id, "user", question, [])
    window = recent_messages(current.db_path, session_id, current.history_limit)
    standalone = _rewrite(question, prior)
    hits = hybrid_search(load_chunks(current.db_path), standalone, _query_vector(standalone), current.top_k)
    prompt = [
        {"role": "system", "content": SYSTEM_PROMPT},
        *[{"role": item["role"], "content": item["content"]} for item in window[:-1]],
        {"role": "user", "content": _context_message(question, hits)},
    ]
    return Turn(session_id, created, question, standalone, prompt, hits)


def end_turn(turn: Turn, answer: str) -> dict:
    sources = [_public_hit(hit) for hit in turn.hits]
    add_message(settings().db_path, turn.session_id, "assistant", answer, sources)
    if turn.created:
        touch_session(settings().db_path, turn.session_id, turn.question[:48])
    return {
        "session_id": turn.session_id,
        "answer": answer,
        "sources": sources,
        "query": turn.query,
    }


def chat(message: str, session_id: str | None = None) -> dict:
    turn = begin_turn(message, session_id)
    answer = complete(turn.prompt, temperature=0.2)
    return end_turn(turn, answer)


def iter_chat_events(message: str, session_id: str | None = None):
    turn = begin_turn(message, session_id)
    yield {
        "type": "meta",
        "session_id": turn.session_id,
        "query": turn.query,
        "sources": [_public_hit(hit) for hit in turn.hits],
    }
    parts: list[str] = []
    for token in stream_complete(turn.prompt, temperature=0.2):
        parts.append(token)
        yield {"type": "token", "text": token}
    answer = "".join(parts).strip()
    end_turn(turn, answer)
    yield {"type": "done", "answer": answer}


def _public_hit(hit: dict) -> dict:
    text = hit.get("text") or ""
    return {
        "article_id": hit["article_id"],
        "title": hit["title"],
        "filename": hit["filename"],
        "score": hit.get("score", 0),
        "excerpt": text[:240],
    }
