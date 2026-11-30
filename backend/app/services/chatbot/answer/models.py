"""Stable data contracts for the chatbot answer pipeline."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Mapping


@dataclass(frozen=True, slots=True)
class ChatTurn:
    role: str
    content: str


@dataclass(frozen=True, slots=True)
class UiContext:
    screen: str
    region: str | None = None
    target: str | None = None
    compare_region: str | None = None


@dataclass(frozen=True, slots=True)
class AnswerTrace:
    intent: str
    capability_names: tuple[str, ...]
    fact_ids: tuple[str, ...]
    fallback_reason: str | None
    rejected_claim_count: int
    latency_ms: int
    model: str | None
    prompt_tokens: int | None
    completion_tokens: int | None
    answer_mode: str
    planner_strategy: str | None = None
    subject_ids: tuple[str, ...] = ()
    evidence_roles: tuple[str, ...] = ()
    cross_screen_from: str | None = None
    referenced_screens: tuple[str, ...] = ()


@dataclass(frozen=True, slots=True)
class ChatAnswer:
    answer: str
    answer_mode: str
    sources: tuple[str, ...]
    citations: tuple[Mapping[str, str], ...]
    caveats: tuple[str, ...]
    suggested_questions: tuple[str, ...]
    context_version: str | None
    omitted_claim_count: int
    trace: AnswerTrace

    def to_response(self) -> dict[str, Any]:
        """Keep trace server-side so the established HTTP contract is unchanged."""

        return {
            "answer": self.answer,
            "sources": list(self.sources),
            "citations": [dict(item) for item in self.citations],
            "caveats": list(self.caveats),
            "suggested_questions": list(self.suggested_questions),
            "answer_mode": self.answer_mode,
            "context_version": self.context_version,
            "omitted_claim_count": self.omitted_claim_count,
        }
