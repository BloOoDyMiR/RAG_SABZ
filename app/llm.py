from __future__ import annotations

from functools import lru_cache

from openai import OpenAI

from app.config import settings
from app.textutil import safe_error


class LLMError(RuntimeError):
    pass


@lru_cache(maxsize=4)
def _client(base_url: str, api_key: str) -> OpenAI:
    return OpenAI(base_url=base_url, api_key=api_key, timeout=90)


def client() -> OpenAI:
    current = settings()
    if not current.api_key:
        raise LLMError("API_KEY is missing. Add it to .env.")
    return _client(current.base_url, current.api_key)


def embed_texts(texts: list[str]) -> list[list[float]]:
    if not texts:
        return []
    current = settings()
    prepared = [text if text.strip() else " " for text in texts]
    vectors: list[list[float] | None] = [None] * len(prepared)
    try:
        for start in range(0, len(prepared), 16):
            batch = prepared[start : start + 16]
            response = client().embeddings.create(model=current.embed_model, input=batch)
            items = list(response.data)
            indexes = [getattr(item, "index", None) for item in items]
            if len(set(indexes)) != len(items):
                pairs = enumerate(items)
            else:
                pairs = ((item.index, item) for item in items)
            for offset, item in pairs:
                vectors[start + offset] = item.embedding
    except LLMError:
        raise
    except Exception as exc:
        raise LLMError(safe_error(exc)) from exc
    if any(vector is None for vector in vectors):
        raise LLMError("The embedding API returned an incomplete batch.")
    return vectors  # type: ignore[return-value]


def stream_complete(messages: list[dict], temperature: float = 0.2, max_tokens: int = 700):
    current = settings()
    try:
        response = client().chat.completions.create(
            model=current.chat_model,
            messages=messages,
            temperature=temperature,
            max_tokens=max_tokens,
            stream=True,
        )
        for chunk in response:
            if not chunk.choices:
                continue
            text = chunk.choices[0].delta.content or ""
            if text:
                yield text
    except LLMError:
        raise
    except Exception as exc:
        raise LLMError(safe_error(exc)) from exc


def complete(messages: list[dict], temperature: float = 0.2, max_tokens: int = 700) -> str:
    current = settings()
    try:
        response = client().chat.completions.create(
            model=current.chat_model,
            messages=messages,
            temperature=temperature,
            max_tokens=max_tokens,
        )
    except LLMError:
        raise
    except Exception as exc:
        raise LLMError(safe_error(exc)) from exc
    content = response.choices[0].message.content if response.choices else ""
    return (content or "").strip()
