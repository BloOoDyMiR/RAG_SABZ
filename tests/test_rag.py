from __future__ import annotations

from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from app.chunking import chunk_markdown, chunk_upload
from app.config import settings
from app.db import init_db
from app.main import create_app
from app.retrieve import hybrid_search
from app.service import bm25_document
from app.textutil import normalize, tokenize

ROOT = Path(__file__).resolve().parents[1]
SAMPLE = """---
document_version: "1.0"
runtime_verified: false
---

# نمونه

## KB-INS-001 | نام بیمه و کد داروخانه

**بخش برنامه:** ایجاد بیمه
**عبارت‌های جست‌وجو:** کد داروخانه، ایجاد بیمه

کد داروخانه اختیاری است.

## KB-INS-006 | الزام تکمیل فیلد

**عبارت‌های جست‌وجو:** فیلد الزامی، Enter

تکمیل فیلد با مسیر Enter یکی نیست.

## KB-SUP-007 | مشمول همه محصولات در تکمیلی

**محدودیت:** این گزینه در ویرایش بیمه تکمیلی نیست
**عبارت‌های جست‌وجو:** مشمول همه محصولات، ویرایش بیمه تکمیلی

این گزینه فقط هنگام ایجاد است.
"""


def test_normalize_folds_arabic_letters_and_digits():
    assert normalize("كُد داروخانه ۱۲") == "کد داروخانه 12"
    assert "مرتبکردن" in tokenize("مرتب‌کردن لیست")
    assert "مرتب" in tokenize("مرتب‌کردن لیست")
    assert tokenize("بیمه، لیست؟") == ["بیمه", "لیست"]


def test_markdown_articles_keep_ids_and_phrases():
    drafts = chunk_markdown(SAMPLE, "sample.md")
    by_id = {draft.article_id: draft for draft in drafts}
    assert set(by_id) >= {"KB-INS-001", "KB-INS-006", "KB-SUP-007"}
    assert "کد داروخانه" in by_id["KB-INS-001"].search_phrases
    assert by_id["KB-INS-001"].meta["runtime_verified"] == "false"


def test_bm25_prefers_the_article_with_the_option_name():
    drafts = [draft for draft in chunk_markdown(SAMPLE, "sample.md") if draft.article_id.startswith("KB-")]
    chunks = [
        {
            "bm25_text": bm25_document(draft),
            "embedding_vector": None,
            "article_id": draft.article_id,
            "title": draft.title,
            "text": draft.text,
            "filename": "sample.md",
        }
        for draft in drafts
    ]
    hits = hybrid_search(chunks, "کد داروخانه در ایجاد بیمه اجباری است؟", None, k=2)
    assert hits[0]["article_id"] == "KB-INS-001"


def test_real_support_file_has_nineteen_articles():
    path = ROOT / "insurance-support.sample.fa.md"
    if not path.exists():
        pytest.skip("local knowledge file is not in the checkout")
    drafts = chunk_markdown(path.read_text(encoding="utf-8"), path.name)
    ids = [draft.article_id for draft in drafts if draft.article_id.startswith("KB-")]
    assert len(ids) == 19
    assert len(set(ids)) == 19
    assert ids[0] == "KB-INS-001"
    assert "KB-SUP-007" in ids


def test_real_pdf_extracts_text():
    pdfs = list(ROOT.glob("*.pdf"))
    if not pdfs:
        pytest.skip("local product pdf is not in the checkout")
    drafts = chunk_upload(pdfs[0].name, pdfs[0].read_bytes())
    assert len(drafts) >= 8
    assert any("دارو" in draft.text or "نسخه" in draft.text for draft in drafts)


def test_api_upload_chat_and_ten_message_window(tmp_path, monkeypatch):
    monkeypatch.setenv("DATA_DIR", str(tmp_path))
    init_db(settings().db_path)
    calls = []

    def fake_embed(texts):
        return [[float(len(tokenize(text))), 1.0, 0.0] for text in texts]

    def fake_complete(messages, temperature=0.2, max_tokens=700):
        calls.append(messages)
        if messages[0]["content"].startswith("سؤال فعلی"):
            return "کد داروخانه اجباری است؟"
        return "واردکردن کد داروخانه اختیاری است. KB-INS-001"

    monkeypatch.setattr("app.service.embed_texts", fake_embed)
    monkeypatch.setattr("app.service.complete", fake_complete)

    with TestClient(create_app()) as client:
        uploaded = client.post(
            "/api/documents",
            files={"file": ("guide.md", SAMPLE.encode("utf-8"), "text/markdown")},
        )
        assert uploaded.status_code == 200, uploaded.text
        body = uploaded.json()
        assert body["chunks"] >= 3
        assert body["embedded"] == body["chunks"]
        assert body["replaced"] is False

        duplicate = client.post(
            "/api/documents",
            files={"file": ("guide.md", (SAMPLE + "\nتغییر").encode("utf-8"), "text/markdown")},
        )
        assert duplicate.status_code == 409, duplicate.text

        blocked = client.post(
            f"/api/documents/{body['id']}/replace",
            files={"file": ("guide.md", (SAMPLE + "\nتغییر").encode("utf-8"), "text/markdown")},
        )
        assert blocked.status_code == 401

        signed_in = client.post(
            "/api/admin/login",
            json={"username": "jackson", "password": "jacksonhernandez"},
        )
        assert signed_in.status_code == 200, signed_in.text
        key = client.post("/api/admin/key").json()["api_key"]
        assert key
        client.post("/api/admin/logout")

        replaced = client.post(
            f"/api/documents/{body['id']}/replace",
            files={"file": ("guide.md", (SAMPLE + "\nتغییر").encode("utf-8"), "text/markdown")},
            headers={"X-API-Key": key},
        )
        assert replaced.status_code == 200, replaced.text
        assert replaced.json()["replaced"] is True
        assert len(client.get("/api/documents").json()) == 1

        listed = client.get("/api/documents")
        assert listed.json()[0]["filename"] == "guide.md"

        schema = client.get("/openapi.json").json()
        upload_schema = schema["paths"]["/api/documents"]["post"]["requestBody"]["content"]["multipart/form-data"]["schema"]
        if "$ref" in upload_schema:
            name = upload_schema["$ref"].rsplit("/", 1)[-1]
            upload_schema = schema["components"]["schemas"][name]
        file_field = upload_schema["properties"]["file"]
        assert file_field.get("format") == "binary" or file_field.get("contentMediaType")
        assert file_field.get("type") != "array"
        assert "/api/sessions" not in schema["paths"]

        found = client.post("/api/retrieve", json={"query": "کد داروخانه", "k": 2})
        assert found.status_code == 200
        assert found.json()[0]["article_id"] == "KB-INS-001"

        first = client.post("/api/chat", json={"message": "کد داروخانه اجباری است؟"})
        assert first.status_code == 200, first.text
        payload = first.json()
        assert "KB-INS-001" in payload["answer"]
        assert payload["sources"][0]["article_id"] == "KB-INS-001"
        assert payload["history"][0]["content"] == "کد داروخانه اجباری است؟"

        for number in range(6):
            reply = client.post("/api/chat", json={"message": f"سؤال پیگیری {number}"})
            assert reply.status_code == 200, reply.text

        answer_calls = [call for call in calls if call[0]["content"].startswith("به سؤال")]
        last_dialog = [item for item in answer_calls[-1] if item["role"] != "system"]
        assert len(last_dialog) == 10
        assert "دانش بازیابی‌شده" in last_dialog[-1]["content"]

        history = client.get("/api/history")
        assert history.status_code == 200
        assert len(history.json()) == 14
        cleared = client.delete("/api/history")
        assert cleared.status_code == 200
        assert client.get("/api/history").json() == []

        denied = client.put(
            "/api/settings",
            json={"history_limit": 2, "top_k": 3, "temperature": 0.1, "max_tokens": 200, "lexical_weight": 0.8},
        )
        assert denied.status_code == 401
        saved = client.put(
            "/api/settings",
            json={"history_limit": 2, "top_k": 3, "temperature": 0.1, "max_tokens": 200, "lexical_weight": 0.8},
            headers={"X-API-Key": key},
        )
        assert saved.status_code == 200, saved.text
        assert saved.json()["history_limit"] == 2
        assert client.get("/api/settings").json()["top_k"] == 3

        removed = client.delete(
            f"/api/documents/{replaced.json()['id']}",
            headers={"X-API-Key": key},
        )
        assert removed.status_code == 200
        assert client.get("/api/documents").json() == []


def test_chat_stream_emits_tokens(tmp_path, monkeypatch):
    monkeypatch.setenv("DATA_DIR", str(tmp_path))
    init_db(settings().db_path)

    def fake_embed(texts):
        return [[float(len(tokenize(text))), 1.0, 0.0] for text in texts]

    def fake_stream(messages, temperature=0.2, max_tokens=700):
        yield "واردکردن کد داروخانه "
        yield "اختیاری است. KB-INS-001"

    monkeypatch.setattr("app.service.embed_texts", fake_embed)
    monkeypatch.setattr("app.service.stream_complete", fake_stream)

    with TestClient(create_app()) as client:
        client.post(
            "/api/documents",
            files={"file": ("guide.md", SAMPLE.encode("utf-8"), "text/markdown")},
        )
        response = client.post("/api/chat/stream", json={"message": "کد داروخانه اجباری است؟"})
        assert response.status_code == 200, response.text
        assert response.headers["content-type"].startswith("text/event-stream")
        body = response.text
        assert '"type": "meta"' in body or '"type":"meta"' in body
        assert "واردکردن کد داروخانه" in body
        assert "KB-INS-001" in body
        assert "history" in body
        history = client.get("/api/history")
        assert history.status_code == 200
        assert history.json()[0]["content"].startswith("کد داروخانه")


def test_rejects_unknown_file_type(tmp_path, monkeypatch):
    monkeypatch.setenv("DATA_DIR", str(tmp_path))
    init_db(settings().db_path)
    with TestClient(create_app()) as client:
        response = client.post(
            "/api/documents",
            files={"file": ("notes.docx", b"hello", "application/octet-stream")},
        )
        assert response.status_code == 400
