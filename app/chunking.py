from __future__ import annotations

import re
from dataclasses import dataclass, field
from io import BytesIO
from pathlib import Path

from pypdf import PdfReader

_HEADING = re.compile(r"(?m)^(?=## )")
_ARTICLE = re.compile(r"^(KB-(?:INS|SUP)-\d+)\s*\|\s*(.+)$")
_SLUG = re.compile(r"[^\w\u0600-\u06FF]+", re.UNICODE)


@dataclass
class Draft:
    article_id: str
    title: str
    text: str
    search_phrases: str = ""
    meta: dict = field(default_factory=dict)


def split_frontmatter(text: str) -> tuple[dict[str, str], str]:
    lines = text.splitlines()
    if not lines or lines[0].strip() != "---":
        return {}, text
    meta: dict[str, str] = {}
    for index, line in enumerate(lines[1:], start=1):
        if line.strip() == "---":
            return meta, "\n".join(lines[index + 1 :])
        if not line.strip() or line.startswith((" ", "\t", "-")):
            continue
        if ":" not in line:
            continue
        key, value = line.split(":", 1)
        meta[key.strip()] = value.strip().strip('"').strip("'")
    return {}, text


def _slug(text: str) -> str:
    cleaned = _SLUG.sub("-", text).strip("-")
    return cleaned[:60] or "section"


def _phrases(section: str) -> str:
    found: list[str] = []
    for line in section.splitlines():
        stripped = line.strip()
        if "عبارت" in stripped and "جست" in stripped and (":" in stripped or "：" in stripped):
            rest = stripped.split(":", 1)[-1] if ":" in stripped else stripped.split("：", 1)[-1]
            found.append(rest.replace("*", "").strip())
        elif stripped.startswith("**") and any(
            label in stripped for label in ("بخش", "محل", "محدودیت", "دامنه")
        ):
            found.append(stripped.replace("*", "").strip())
    return "\n".join(item for item in found if item)


def chunk_plain(
    text: str,
    filename: str,
    meta: dict | None = None,
    size: int = 1400,
    overlap: int = 200,
) -> list[Draft]:
    text = text.strip()
    if not text:
        return []
    stem = Path(filename).stem
    meta = dict(meta or {})
    drafts: list[Draft] = []
    start = 0
    number = 1
    while start < len(text):
        end = min(len(text), start + size)
        if end < len(text):
            cut = text.rfind("\n", start + size // 2, end)
            if cut != -1:
                end = cut
        piece = text[start:end].strip()
        if piece:
            drafts.append(
                Draft(
                    article_id=f"{stem}-{number}",
                    title=piece.splitlines()[0][:80],
                    text=piece,
                    meta=dict(meta),
                )
            )
            number += 1
        if end >= len(text):
            break
        next_start = end - overlap
        start = end if next_start <= start else next_start
    return drafts


def chunk_markdown(text: str, filename: str) -> list[Draft]:
    meta, body = split_frontmatter(text)
    body = body.strip()
    if not body:
        return []
    parts = [part.strip() for part in _HEADING.split(body) if part.strip()]
    articles = [part for part in parts if part.startswith("## ")]
    if not articles:
        return chunk_plain(body, filename, meta)

    drafts: list[Draft] = []
    intro = parts[0] if not parts[0].startswith("## ") else ""
    if len(intro) >= 40:
        drafts.append(
            Draft(
                article_id=f"{Path(filename).stem}#intro",
                title=intro.splitlines()[0].lstrip("# ").strip()[:80] or "مقدمه",
                text=intro,
                meta=dict(meta),
            )
        )
    for part in articles:
        lines = part.splitlines()
        heading = lines[0][3:].strip()
        match = _ARTICLE.match(heading)
        if match:
            article_id, title = match.group(1), match.group(2).strip()
        else:
            article_id, title = _slug(heading), heading
        if len(part) <= 6000:
            drafts.append(
                Draft(
                    article_id=article_id,
                    title=title,
                    text=part,
                    search_phrases=_phrases(part),
                    meta=dict(meta),
                )
            )
            continue
        for index, piece in enumerate(chunk_plain(part, f"{article_id}.md", meta, size=3500, overlap=300), start=1):
            piece.article_id = f"{article_id}-{index}"
            piece.title = title
            piece.search_phrases = _phrases(part)
            drafts.append(piece)
    return drafts


def _clean_pdf(text: str) -> str:
    text = text.replace("\x00", " ").replace("\f", "\n")
    return text.strip()


def chunk_pdf(data: bytes, filename: str) -> list[Draft]:
    reader = PdfReader(BytesIO(data))
    drafts: list[Draft] = []
    for number, page in enumerate(reader.pages, start=1):
        text = _clean_pdf(page.extract_text() or "")
        if not text:
            continue
        meta = {"page": number, "source": "pdf"}
        if len(text) <= 1800:
            drafts.append(
                Draft(
                    article_id=f"p{number}",
                    title=f"صفحه {number}",
                    text=text,
                    meta=meta,
                )
            )
            continue
        for piece in chunk_plain(text, f"p{number}.txt", meta, size=1400, overlap=150):
            piece.title = f"صفحه {number}"
            drafts.append(piece)
    return drafts


def chunk_upload(filename: str, data: bytes) -> list[Draft]:
    suffix = Path(filename).suffix.lower()
    if suffix == ".pdf":
        return chunk_pdf(data, filename)
    if suffix in {".md", ".markdown", ".txt"}:
        text = data.decode("utf-8-sig", errors="replace")
        if suffix == ".txt":
            return chunk_plain(text, filename)
        return chunk_markdown(text, filename)
    raise ValueError("Only .md, .txt, and .pdf files can be indexed.")
