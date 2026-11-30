"""Deterministic, heading-aware helpers for building the chatbot index."""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
import re
from collections.abc import Iterable, Mapping


INDEX_VERSION = "2"
CHUNKER_VERSION = "heading-v1"
_ATX_HEADING = re.compile(r"^(#{1,6})[ \t]+(.+?)[ \t]*#*[ \t]*$")


@dataclass(frozen=True)
class MarkdownSection:
    """A Markdown section and the heading hierarchy that owns it."""

    heading: str | None
    heading_level: int | None
    heading_path: tuple[str, ...]
    body: str


def _normalise_text(text: str) -> str:
    return text.replace("\r\n", "\n").replace("\r", "\n").strip()


def split_markdown_sections(text: str) -> tuple[MarkdownSection, ...]:
    """Split ATX Markdown into sections without losing preamble or empty sections."""

    normalised = _normalise_text(text)
    if not normalised:
        return ()

    sections: list[MarkdownSection] = []
    heading_stack: list[str] = []
    current_heading: str | None = None
    current_level: int | None = None
    current_path: tuple[str, ...] = ()
    body_lines: list[str] = []

    def finish_section() -> None:
        body = "\n".join(body_lines).strip()
        if current_heading is not None or body:
            sections.append(
                MarkdownSection(current_heading, current_level, current_path, body)
            )

    for line in normalised.split("\n"):
        match = _ATX_HEADING.match(line)
        if match is None:
            body_lines.append(line)
            continue

        finish_section()
        level = len(match.group(1))
        heading = match.group(2).strip()
        heading_stack[level - 1 :] = []
        while len(heading_stack) < level - 1:
            heading_stack.append("")
        heading_stack.append(heading)
        current_heading = heading
        current_level = level
        current_path = tuple(part for part in heading_stack if part)
        body_lines = []

    finish_section()
    return tuple(sections)


def _chunk_id(
    source: str,
    section_index: int,
    part_index: int,
    heading_path: tuple[str, ...],
    text: str,
) -> str:
    identity = json.dumps(
        [source, section_index, part_index, list(heading_path), text],
        ensure_ascii=False,
        separators=(",", ":"),
    ).encode("utf-8")
    return hashlib.sha256(identity).hexdigest()


def chunk_markdown(
    source: str,
    text: str,
    *,
    max_chars: int = 600,
    overlap: int = 100,
) -> list[dict[str, object]]:
    """Create deterministic chunks, splitting only sections over ``max_chars``.

    Every chunk carries its complete heading path. The visible chunk text also
    starts with that path, so later parts of a long section retain their context.
    Sections that hold only a heading are skipped: they carry no answer.
    """

    if not source.strip():
        raise ValueError("source must not be empty")
    if max_chars <= 0:
        raise ValueError("max_chars must be positive")
    if overlap < 0:
        raise ValueError("overlap must not be negative")
    if overlap >= max_chars:
        raise ValueError("overlap must be smaller than max_chars")

    chunks: list[dict[str, object]] = []
    for section_index, section in enumerate(split_markdown_sections(text)):
        prefix = " > ".join(section.heading_path)
        if not section.body:
            # A heading with no body answers nothing, yet its short text scores
            # high against short questions and crowds out real content.
            continue
        complete_text = f"{prefix}\n\n{section.body}" if prefix else section.body

        if len(complete_text) <= max_chars:
            parts = [complete_text]
        else:
            # Reserve room for the heading context on every continuation chunk.
            marker = f"{prefix}\n\n" if prefix else ""
            capacity = max_chars - len(marker)
            if capacity <= overlap:
                raise ValueError("max_chars is too small for the section heading and overlap")
            body = section.body
            parts = []
            start = 0
            while start < len(body):
                parts.append(f"{marker}{body[start : start + capacity]}")
                if start + capacity >= len(body):
                    break
                start += capacity - overlap

        for part_index, part in enumerate(parts):
            chunks.append(
                {
                    "chunk_id": _chunk_id(
                        source,
                        section_index,
                        part_index,
                        section.heading_path,
                        part,
                    ),
                    "source": source,
                    "section": prefix or "本文",
                    "heading": section.heading,
                    "heading_path": list(section.heading_path),
                    "section_index": section_index,
                    "part_index": part_index,
                    "text": part,
                }
            )
    return chunks


def knowledge_file_hashes(files: Mapping[str, str]) -> dict[str, str]:
    """Return source hashes independent of mapping insertion order and newlines."""

    return {
        source: hashlib.sha256(_normalise_text(files[source]).encode("utf-8")).hexdigest()
        for source in sorted(files)
    }


def build_index_manifest(
    knowledge_files: Mapping[str, str],
    chunks: Iterable[Mapping[str, object]],
    *,
    embedding_model: str,
    index_version: str = INDEX_VERSION,
    chunker_version: str = CHUNKER_VERSION,
) -> dict[str, object]:
    """Build a reproducible manifest for an index build."""

    if not embedding_model.strip():
        raise ValueError("embedding_model must not be empty")
    chunk_list = list(chunks)
    hashes = knowledge_file_hashes(knowledge_files)
    fingerprint_payload = {
        "index_version": index_version,
        "chunker_version": chunker_version,
        "embedding_model": embedding_model,
        "knowledge_files": hashes,
        "chunk_ids": [str(chunk["chunk_id"]) for chunk in chunk_list],
    }
    fingerprint = hashlib.sha256(
        json.dumps(
            fingerprint_payload,
            ensure_ascii=False,
            sort_keys=True,
            separators=(",", ":"),
        ).encode("utf-8")
    ).hexdigest()
    return {
        **fingerprint_payload,
        "knowledge_file_count": len(hashes),
        "chunk_count": len(chunk_list),
        "content_fingerprint": fingerprint,
    }


def validate_index(
    index_data: Mapping[str, object], knowledge_files: Mapping[str, str]
) -> list[str]:
    """Return reproducibility errors without calling the embedding provider."""
    manifest = index_data.get("manifest")
    chunks = index_data.get("chunks")
    if not isinstance(manifest, Mapping):
        return ["manifest is missing"]
    if not isinstance(chunks, list):
        return ["chunks must be a list"]
    embedding_model = manifest.get("embedding_model")
    if not isinstance(embedding_model, str) or not embedding_model:
        return ["manifest embedding_model is missing"]
    try:
        expected = build_index_manifest(
            knowledge_files,
            chunks,
            embedding_model=embedding_model,
            index_version=str(manifest.get("index_version") or ""),
            chunker_version=str(manifest.get("chunker_version") or ""),
        )
    except (KeyError, TypeError, ValueError) as exc:
        return [f"invalid index data: {exc}"]

    errors = []
    for field in ("knowledge_files", "chunk_ids", "chunk_count", "content_fingerprint"):
        if manifest.get(field) != expected[field]:
            errors.append(f"manifest {field} does not match current content")
    return errors
