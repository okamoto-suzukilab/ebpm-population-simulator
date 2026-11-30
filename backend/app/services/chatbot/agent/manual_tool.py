"""Bounded retrieval of indexed help pages for the agent."""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from typing import Any


def search_manual(
    query: str,
    *,
    embed_query: Callable[[str], Any],
    search_index: Callable[..., Sequence[Mapping[str, Any]]],
    top_k: int = 8,
) -> list[dict[str, str]]:
    if not isinstance(query, str) or not query.strip():
        raise ValueError("検索語を指定してください。")
    hits = search_index(embed_query(query.strip()), top_k=top_k)
    return [
        {
            "section": str(hit.get("section") or ""),
            "text": str(hit.get("text") or "")[:1800],
            "source": str(hit.get("source") or ""),
        }
        for hit in hits[:top_k]
    ]
