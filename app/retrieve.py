from __future__ import annotations

import numpy as np
from rank_bm25 import BM25Okapi

from app.textutil import tokenize

# Embeddings of these short articles sit in a narrow band, so a clear keyword
# lead has to stay ahead of a slightly nearer vector.
LEXICAL_WEIGHT = 0.7


def _scale(scores: np.ndarray) -> np.ndarray:
    if scores.size == 0:
        return scores
    peak = float(scores.max())
    if peak <= 0:
        return np.zeros_like(scores, dtype=np.float32)
    return scores / peak


def _bm25_scores(chunks: list[dict], query: str) -> np.ndarray:
    if not chunks:
        return np.zeros(0, dtype=np.float32)
    query_tokens = tokenize(query)
    if not query_tokens:
        return np.zeros(len(chunks), dtype=np.float32)
    tokenized = [tokenize(chunk["bm25_text"]) or ["[empty]"] for chunk in chunks]
    return np.asarray(BM25Okapi(tokenized).get_scores(query_tokens), dtype=np.float32)


def _dense_scores(chunks: list[dict], query_vector: np.ndarray | None) -> np.ndarray:
    scores = np.zeros(len(chunks), dtype=np.float32)
    if query_vector is None or not chunks:
        return scores
    indexed = [
        (index, chunk["embedding_vector"])
        for index, chunk in enumerate(chunks)
        if chunk["embedding_vector"] is not None
    ]
    if not indexed:
        return scores
    matrix = np.vstack([vector for _, vector in indexed]).astype(np.float32)
    query = np.asarray(query_vector, dtype=np.float32)
    if matrix.shape[1] != query.shape[0]:
        return scores
    query_norm = np.linalg.norm(query) + 1e-9
    matrix_norm = np.linalg.norm(matrix, axis=1) + 1e-9
    similarities = (matrix @ query) / (matrix_norm * query_norm)
    for (index, _), similarity in zip(indexed, similarities):
        scores[index] = max(float(similarity), 0.0)
    return scores


def hybrid_search(
    chunks: list[dict],
    query: str,
    query_vector: np.ndarray | None,
    k: int = 4,
    lexical_weight: float = LEXICAL_WEIGHT,
) -> list[dict]:
    lexical = _bm25_scores(chunks, query)
    semantic = _dense_scores(chunks, query_vector)
    if semantic.size == 0 or float(semantic.max()) <= 0:
        fused = _scale(lexical)
    elif float(lexical.max()) <= 0:
        fused = _scale(semantic)
    else:
        weight = min(max(float(lexical_weight), 0.0), 1.0)
        fused = weight * _scale(lexical) + (1.0 - weight) * _scale(semantic)
    if fused.size == 0:
        return []
    order = [int(index) for index in np.argsort(fused)[::-1] if fused[index] > 0][:k]
    hits = []
    for index in order:
        hit = dict(chunks[index])
        hit.pop("embedding_vector", None)
        hit.pop("bm25_text", None)
        hit["score"] = round(float(fused[index]), 6)
        hits.append(hit)
    return hits
