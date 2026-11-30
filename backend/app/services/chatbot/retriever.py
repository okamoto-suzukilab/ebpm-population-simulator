"""Pure, defensive vector retrieval for chatbot knowledge chunks."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np


def _metadata(chunk: Mapping[str, Any]) -> Mapping[str, Any]:
    value = chunk.get("metadata")
    return value if isinstance(value, Mapping) else {}


def _field(chunk: Mapping[str, Any], name: str) -> Any:
    """Read fields from either the legacy chunk or its new metadata object."""
    value = chunk.get(name)
    if value is not None:
        return value
    return _metadata(chunk).get(name)


def _chunk_identity(chunk: Mapping[str, Any]) -> tuple[str, str]:
    chunk_id = _field(chunk, "chunk_id")
    if chunk_id not in (None, ""):
        return ("id", str(chunk_id))
    # Legacy indexes have no chunk id. Source + exact text is stable enough to
    # suppress duplicate records without collapsing distinct chunks.
    return (str(_field(chunk, "source") or ""), str(chunk.get("text") or ""))


def _normalised_hit(chunk: Mapping[str, Any], similarity: float) -> dict[str, Any]:
    """Expose schema-independent fields used by answer generation."""
    hit = dict(chunk)
    for name in ("source", "section", "chunk_id"):
        value = _field(chunk, name)
        if value is not None:
            hit[name] = value
    hit["similarity"] = similarity
    return hit


def search(
    chunks: Sequence[Mapping[str, Any]],
    query_vector: Sequence[float] | np.ndarray,
    *,
    top_k: int = 4,
    minimum_similarity: float = -1.0,
    max_chunks_per_section: int = 2,
) -> list[dict[str, Any]]:
    """Return cosine-ranked chunks without mutating the index or query.

    Invalid records (empty, non-finite, zero-length, or dimension-mismatched
    embeddings) are ignored. Returned chunks are shallow copies with a
    ``similarity`` field added.
    """
    if top_k <= 0 or max_chunks_per_section <= 0 or not chunks:
        return []

    try:
        query = np.asarray(query_vector, dtype=np.float64)
    except (TypeError, ValueError):
        return []
    if query.ndim != 1 or query.size == 0 or not np.all(np.isfinite(query)):
        return []
    query_norm = float(np.linalg.norm(query))
    if not np.isfinite(query_norm) or query_norm == 0.0:
        return []
    normalized_query = query / query_norm

    candidates: list[tuple[float, int, Mapping[str, Any]]] = []
    for position, chunk in enumerate(chunks):
        if not isinstance(chunk, Mapping):
            continue
        try:
            embedding = np.asarray(chunk.get("embedding"), dtype=np.float64)
        except (TypeError, ValueError):
            continue
        if (
            embedding.ndim != 1
            or embedding.shape != query.shape
            or not np.all(np.isfinite(embedding))
        ):
            continue
        norm = float(np.linalg.norm(embedding))
        if not np.isfinite(norm) or norm == 0.0:
            continue
        similarity = float(np.dot(embedding / norm, normalized_query))
        if np.isfinite(similarity) and similarity >= minimum_similarity:
            candidates.append((similarity, position, chunk))

    # Position gives deterministic ordering for equal scores.
    candidates.sort(key=lambda item: (-item[0], item[1]))
    hits: list[dict[str, Any]] = []
    seen_chunks: set[tuple[str, str]] = set()
    source_section_counts: dict[tuple[str, str], int] = {}
    for similarity, _, chunk in candidates:
        chunk_identity = _chunk_identity(chunk)
        if chunk_identity in seen_chunks:
            continue

        source = _field(chunk, "source")
        section = _field(chunk, "section")
        source_section = None
        if source not in (None, "") and section not in (None, ""):
            source_section = (str(source), str(section))
            if source_section_counts.get(source_section, 0) >= max_chunks_per_section:
                continue

        seen_chunks.add(chunk_identity)
        if source_section is not None:
            source_section_counts[source_section] = source_section_counts.get(source_section, 0) + 1
        hits.append(_normalised_hit(chunk, similarity))
        if len(hits) >= top_k:
            break
    return hits
