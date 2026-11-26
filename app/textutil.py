from __future__ import annotations

import re

_TOKEN = re.compile(r"[0-9A-Za-z\u0621-\u063A\u0641-\u06CC]+")
_DIACRITICS = re.compile(r"[\u064B-\u0652\u0670\u0640]")
_ARABIC_DIGITS = str.maketrans("٠١٢٣٤٥٦٧٨٩۰۱۲۳۴۵۶۷۸۹", "01234567890123456789")
_LETTERS = str.maketrans(
    {
        "ي": "ی",
        "ى": "ی",
        "ك": "ک",
        "ة": "ه",
        "أ": "ا",
        "إ": "ا",
        "آ": "ا",
        "ؤ": "و",
        "ئ": "ی",
    }
)


def normalize(text: str) -> str:
    """Fold Arabic/Persian variants so BM25 and embeddings see the same words."""
    text = _DIACRITICS.sub("", text)
    text = text.replace("\u200c", "").replace("\u200d", "")
    text = text.translate(_LETTERS).translate(_ARABIC_DIGITS)
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def tokenize(text: str) -> list[str]:
    """Keep both the half-space split and the glued form of Persian compounds."""
    raw = text.replace("\u200d", "")
    spaced = _TOKEN.findall(normalize(raw.replace("\u200c", " ")).lower())
    glued = _TOKEN.findall(normalize(raw.replace("\u200c", "")).lower())
    if spaced == glued:
        return spaced
    seen = set(spaced)
    return spaced + [token for token in glued if token not in seen]


def safe_error(exc: BaseException) -> str:
    text = re.sub(r"sk-[A-Za-z0-9_\-]+", "sk-…", str(exc))
    return text[:300]
