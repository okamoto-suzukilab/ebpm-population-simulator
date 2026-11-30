"""Model-free top-level intent classification."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import Protocol

from app.services.chatbot.answer.conversation import ConversationContext
from app.services.chatbot.answer.models import UiContext
from app.services.chatbot.planner.simulation_knowledge import (
    classify_definite_knowledge_topic,
    classify_weak_knowledge_topic,
)
from app.services.chatbot.router import route_intent


_HOW_TO_TERMS = (
    "見方", "読み方", "使い方", "どこ", "表示", "グラフ", "図", "軸", "凡例", "操作", "手順",
)
_NEXT_CANDIDATE_TERMS = (
    "次に", "他に", "ほかに", "候補", "何を変え", "どれを変え", "優先",
)


@dataclass(frozen=True, slots=True)
class ChatIntentDecision:
    intent: str
    knowledge_topic: str | None = None
    screen_intent: ScreenAnswerIntent | None = None


class ScreenAnswerIntent(Protocol):
    @property
    def strategy(self) -> str: ...

    @property
    def subject_ids(self) -> tuple[str, ...]: ...

    @property
    def requested_roles(self) -> tuple[str, ...]: ...


@dataclass(frozen=True, slots=True)
class ScreenIntentRules:
    classify_definite_topic: Callable[[str], str | None]
    classify_weak_topic: Callable[[str], str | None] | None
    comparison_strategies: frozenset[str]
    screen_strategies: frozenset[str]


SIMULATION_INTENT_RULES = ScreenIntentRules(
    classify_definite_topic=classify_definite_knowledge_topic,
    classify_weak_topic=classify_weak_knowledge_topic,
    comparison_strategies=frozenset({"factual", "interpretive"}),
    screen_strategies=frozenset({"factual", "interpretive", "clarification"}),
)


def resolve_chat_intent(
    question: str,
    *,
    ui_context: UiContext,
    conversation: ConversationContext,
    screen_intent: ScreenAnswerIntent | None,
    rules: ScreenIntentRules = SIMULATION_INTENT_RULES,
) -> ChatIntentDecision:
    """Choose one answer path without calling a model."""

    route = route_intent(question, ui_context.screen)
    if route.intent == "out_of_scope":
        return ChatIntentDecision("out_of_scope")
    topic = rules.classify_definite_topic(question)
    if topic is not None:
        return ChatIntentDecision("general_knowledge", knowledge_topic=topic)
    if rules is not SIMULATION_INTENT_RULES and any(term in question for term in _NEXT_CANDIDATE_TERMS):
        # Overview's next-step wording is ambiguous even when it contains a concrete metric.
        return ChatIntentDecision("next_candidates")
    if route.intent == "comparison":
        if screen_intent is not None and screen_intent.strategy in rules.comparison_strategies:
            return ChatIntentDecision(
                screen_intent.strategy,
                screen_intent=screen_intent,
            )
        return ChatIntentDecision("comparison")
    weak_topic = rules.classify_weak_topic(question) if rules.classify_weak_topic is not None else None
    specifically_selected = bool(
        screen_intent is not None
        and any(subject_id != "scope:all" for subject_id in screen_intent.subject_ids)
    )
    if weak_topic is not None and not specifically_selected:
        return ChatIntentDecision("general_knowledge", knowledge_topic=weak_topic)
    if any(term in question for term in _NEXT_CANDIDATE_TERMS):
        return ChatIntentDecision("next_candidates")
    if any(term in question for term in _HOW_TO_TERMS):
        return ChatIntentDecision("how_to")
    if route.intent in {"manual/how_to", "troubleshooting"}:
        return ChatIntentDecision("how_to")
    if screen_intent is not None and screen_intent.strategy in rules.screen_strategies:
        return ChatIntentDecision(screen_intent.strategy, screen_intent=screen_intent)
    if conversation.previous_was_clarification:
        return ChatIntentDecision("how_to")
    return ChatIntentDecision("clarification", screen_intent=screen_intent)
