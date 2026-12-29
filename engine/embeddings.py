"""Lazy, thread-safe wrapper around FastEmbed's CPU ONNX text embeddings."""

from __future__ import annotations

import logging
import threading
from functools import lru_cache
from typing import Iterable, Sequence

try:
    import numpy as np
except ImportError:  # pragma: no cover - numpy ships with fastembed
    np = None  # type: ignore

from .config import DEFAULT_EMBEDDING_MODEL, MODELS_DIR

log = logging.getLogger("qvx.embeddings")

_model_lock = threading.Lock()
_model = None
_model_name: str | None = None
_unavailable_reason: str | None = None


def load_model(model_name: str | None = None):
    """Load (and cache) the FastEmbed TextEmbedding model.

    Returns None if fastembed is not installed or the model cannot be loaded;
    callers then fall back to keyword-only FTS5 search.
    """
    global _model, _model_name, _unavailable_reason
    name = model_name or DEFAULT_EMBEDDING_MODEL
    with _model_lock:
        if _model is not None and _model_name == name:
            return _model
        if _unavailable_reason and _model_name == name:
            return None
        try:
            from fastembed import TextEmbedding  # type: ignore
        except Exception as exc:  # pragma: no cover - optional dependency
            _unavailable_reason = f"fastembed unavailable: {exc}"
            _model_name = name
            log.warning(_unavailable_reason)
            return None
        try:
            _model = TextEmbedding(model_name=name, cache_dir=str(MODELS_DIR))
            _model_name = name
            _unavailable_reason = None
            log.info("Loaded embedding model %s (local ONNX)", name)
            return _model
        except Exception as exc:
            _unavailable_reason = f"failed to load embedding model {name}: {exc}"
            _model_name = name
            log.warning(_unavailable_reason)
            return None


def embed_texts(texts: Sequence[str], model_name: str | None = None) -> list[np.ndarray] | None:
    """Embed a batch of strings into L2-normalized float32 vectors."""
    if not texts:
        return []
    if np is None:
        log.warning("numpy unavailable; vector search disabled")
        return None
    model = load_model(model_name)
    if model is None:
        return None
    try:
        vectors = [np.asarray(v, dtype=np.float32) for v in model.embed(list(texts))]
    except Exception as exc:
        log.warning("Embedding failed: %s", exc)
        return None
    return [_normalize(v) for v in vectors]


def embed_one(text: str, model_name: str | None = None) -> np.ndarray | None:
    result = embed_texts([text], model_name=model_name)
    return result[0] if result else None


def _normalize(vec: np.ndarray) -> np.ndarray:
    norm = float(np.linalg.norm(vec))
    if norm > 1e-8:
        vec = vec / norm
    return np.asarray(vec, dtype=np.float32)


def is_available() -> bool:
    return load_model() is not None


def status() -> dict:
    return {
        "available": is_available(),
        "model": _model_name or DEFAULT_EMBEDDING_MODEL,
        "error": _unavailable_reason,
    }


@lru_cache(maxsize=256)
def cached_query_embedding(query: str, model_name: str | None = None) -> bytes | None:
    """Cache recent query embeddings as raw float32 bytes."""
    vec = embed_one(query, model_name=model_name)
    return vec.tobytes() if vec is not None else None
