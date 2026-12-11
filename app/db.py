from __future__ import annotations

import json
import sqlite3
from datetime import datetime, timezone
from pathlib import Path

import numpy as np


def utcnow() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def connect(path: Path) -> sqlite3.Connection:
    path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(path)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON")
    return conn


def init_db(path: Path) -> None:
    with connect(path) as conn:
        conn.executescript(
            """
            CREATE TABLE IF NOT EXISTS documents (
                id INTEGER PRIMARY KEY,
                filename TEXT NOT NULL UNIQUE,
                content_hash TEXT NOT NULL,
                embed_model TEXT,
                created_at TEXT NOT NULL
            );
            CREATE TABLE IF NOT EXISTS chunks (
                id INTEGER PRIMARY KEY,
                document_id INTEGER NOT NULL REFERENCES documents(id) ON DELETE CASCADE,
                article_id TEXT NOT NULL,
                title TEXT NOT NULL,
                search_phrases TEXT NOT NULL DEFAULT '',
                text TEXT NOT NULL,
                bm25_text TEXT NOT NULL,
                embedding BLOB,
                embedding_dim INTEGER,
                meta_json TEXT NOT NULL DEFAULT '{}'
            );
            CREATE TABLE IF NOT EXISTS sessions (
                id TEXT PRIMARY KEY,
                title TEXT NOT NULL,
                created_at TEXT NOT NULL,
                updated_at TEXT NOT NULL
            );
            CREATE TABLE IF NOT EXISTS messages (
                id INTEGER PRIMARY KEY,
                session_id TEXT NOT NULL REFERENCES sessions(id) ON DELETE CASCADE,
                role TEXT NOT NULL,
                content TEXT NOT NULL,
                sources_json TEXT NOT NULL DEFAULT '[]',
                created_at TEXT NOT NULL
            );
            CREATE TABLE IF NOT EXISTS app_settings (
                key TEXT PRIMARY KEY,
                value TEXT NOT NULL
            );
            """
        )


RUNTIME_FIELDS = {
    "history_limit": (int, 1, 30, 10),
    "top_k": (int, 1, 8, 4),
    "temperature": (float, 0.0, 1.0, 0.2),
    "max_tokens": (int, 64, 2000, 700),
    "lexical_weight": (float, 0.0, 1.0, 0.7),
}


def get_runtime(path: Path) -> dict:
    with connect(path) as conn:
        rows = conn.execute("SELECT key, value FROM app_settings").fetchall()
    stored = {row["key"]: row["value"] for row in rows}
    values = {}
    for key, (kind, low, high, default) in RUNTIME_FIELDS.items():
        try:
            value = kind(stored.get(key, default))
        except (TypeError, ValueError):
            value = default
        if value < low or value > high:
            value = default
        values[key] = value
    return values


def setting_value(path: Path, key: str) -> str | None:
    with connect(path) as conn:
        row = conn.execute("SELECT value FROM app_settings WHERE key = ?", (key,)).fetchone()
    return None if row is None else str(row["value"])


def store_setting(path: Path, key: str, value: str) -> None:
    with connect(path) as conn:
        conn.execute(
            """
            INSERT INTO app_settings (key, value) VALUES (?, ?)
            ON CONFLICT (key) DO UPDATE SET value = excluded.value
            """,
            (key, value),
        )


def save_runtime(path: Path, values: dict) -> dict:
    with connect(path) as conn:
        for key, (_kind, _low, _high, _default) in RUNTIME_FIELDS.items():
            if key not in values:
                continue
            conn.execute(
                """
                INSERT INTO app_settings (key, value) VALUES (?, ?)
                ON CONFLICT (key) DO UPDATE SET value = excluded.value
                """,
                (key, str(values[key])),
            )
    return get_runtime(path)


def pack_vector(values: list[float]) -> tuple[bytes, int]:
    array = np.asarray(values, dtype=np.float32)
    return array.tobytes(), int(array.size)


def unpack_vector(blob: bytes | None, dim: int | None) -> np.ndarray | None:
    if not blob or not dim:
        return None
    return np.frombuffer(blob, dtype=np.float32, count=dim).copy()


def list_documents(path: Path) -> list[dict]:
    with connect(path) as conn:
        rows = conn.execute(
            """
            SELECT d.id, d.filename, d.created_at, d.embed_model,
                   COUNT(c.id) AS chunks,
                   SUM(CASE WHEN c.embedding IS NOT NULL THEN 1 ELSE 0 END) AS embedded
            FROM documents d
            LEFT JOIN chunks c ON c.document_id = d.id
            GROUP BY d.id
            ORDER BY d.id DESC
            """
        ).fetchall()
    return [dict(row) for row in rows]


def document_by_id(path: Path, document_id: int) -> sqlite3.Row | None:
    with connect(path) as conn:
        return conn.execute("SELECT * FROM documents WHERE id = ?", (document_id,)).fetchone()


def document_by_filename(path: Path, filename: str) -> sqlite3.Row | None:
    with connect(path) as conn:
        return conn.execute(
            "SELECT * FROM documents WHERE filename = ?",
            (filename,),
        ).fetchone()


def replace_document(
    path: Path,
    filename: str,
    content_hash: str,
    embed_model: str | None,
    rows: list[dict],
) -> int:
    with connect(path) as conn:
        conn.execute("DELETE FROM documents WHERE filename = ?", (filename,))
        cursor = conn.execute(
            """
            INSERT INTO documents (filename, content_hash, embed_model, created_at)
            VALUES (?, ?, ?, ?)
            """,
            (filename, content_hash, embed_model, utcnow()),
        )
        document_id = int(cursor.lastrowid)
        conn.executemany(
            """
            INSERT INTO chunks (
                document_id, article_id, title, search_phrases, text, bm25_text,
                embedding, embedding_dim, meta_json
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            [
                (
                    document_id,
                    row["article_id"],
                    row["title"],
                    row["search_phrases"],
                    row["text"],
                    row["bm25_text"],
                    row["embedding"],
                    row["embedding_dim"],
                    json.dumps(row["meta"], ensure_ascii=False),
                )
                for row in rows
            ],
        )
        return document_id


def delete_document(path: Path, document_id: int) -> bool:
    with connect(path) as conn:
        cursor = conn.execute("DELETE FROM documents WHERE id = ?", (document_id,))
        return cursor.rowcount > 0


def load_chunks(path: Path) -> list[dict]:
    with connect(path) as conn:
        rows = conn.execute(
            """
            SELECT c.id, c.document_id, c.article_id, c.title, c.search_phrases,
                   c.text, c.bm25_text, c.embedding, c.embedding_dim, c.meta_json,
                   d.filename
            FROM chunks c
            JOIN documents d ON d.id = c.document_id
            ORDER BY c.id
            """
        ).fetchall()
    chunks = []
    for row in rows:
        item = dict(row)
        item["embedding_vector"] = unpack_vector(item.pop("embedding"), item["embedding_dim"])
        item["meta"] = json.loads(item.pop("meta_json") or "{}")
        chunks.append(item)
    return chunks


def create_session(path: Path, session_id: str, title: str) -> None:
    now = utcnow()
    with connect(path) as conn:
        conn.execute(
            """
            INSERT INTO sessions (id, title, created_at, updated_at)
            VALUES (?, ?, ?, ?)
            """,
            (session_id, title, now, now),
        )


def touch_session(path: Path, session_id: str, title: str | None = None) -> None:
    with connect(path) as conn:
        if title is None:
            conn.execute(
                "UPDATE sessions SET updated_at = ? WHERE id = ?",
                (utcnow(), session_id),
            )
        else:
            conn.execute(
                "UPDATE sessions SET title = ?, updated_at = ? WHERE id = ?",
                (title, utcnow(), session_id),
            )


def session_exists(path: Path, session_id: str) -> bool:
    with connect(path) as conn:
        row = conn.execute("SELECT 1 FROM sessions WHERE id = ?", (session_id,)).fetchone()
    return row is not None


def add_message(path: Path, session_id: str, role: str, content: str, sources: list[dict]) -> int:
    with connect(path) as conn:
        cursor = conn.execute(
            """
            INSERT INTO messages (session_id, role, content, sources_json, created_at)
            VALUES (?, ?, ?, ?, ?)
            """,
            (session_id, role, content, json.dumps(sources, ensure_ascii=False), utcnow()),
        )
        conn.execute(
            "UPDATE sessions SET updated_at = ? WHERE id = ?",
            (utcnow(), session_id),
        )
        return int(cursor.lastrowid)


def list_sessions(path: Path) -> list[dict]:
    with connect(path) as conn:
        rows = conn.execute(
            "SELECT id, title, created_at, updated_at FROM sessions ORDER BY updated_at DESC"
        ).fetchall()
    return [dict(row) for row in rows]


def list_messages(path: Path, session_id: str) -> list[dict]:
    with connect(path) as conn:
        rows = conn.execute(
            """
            SELECT id, role, content, sources_json, created_at
            FROM messages WHERE session_id = ? ORDER BY id
            """,
            (session_id,),
        ).fetchall()
    messages = []
    for row in rows:
        item = dict(row)
        item["sources"] = json.loads(item.pop("sources_json") or "[]")
        messages.append(item)
    return messages


def recent_messages(path: Path, session_id: str, limit: int) -> list[dict]:
    with connect(path) as conn:
        rows = conn.execute(
            """
            SELECT role, content FROM messages
            WHERE session_id = ? ORDER BY id DESC LIMIT ?
            """,
            (session_id, limit),
        ).fetchall()
    return [dict(row) for row in reversed(rows)]


def delete_session(path: Path, session_id: str) -> bool:
    with connect(path) as conn:
        cursor = conn.execute("DELETE FROM sessions WHERE id = ?", (session_id,))
        return cursor.rowcount > 0


def clear_history(path: Path, session_id: str) -> None:
    delete_session(path, session_id)
