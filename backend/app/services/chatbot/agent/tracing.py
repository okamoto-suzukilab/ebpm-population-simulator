"""Development-only, fail-open trace boundary for one agent question."""

from __future__ import annotations

from collections.abc import Callable
from typing import TypeVar

from app.services.chatbot.workflow_observer import WorkflowObserver, answer_workflow_observer_from_environment

T = TypeVar("T")


def observe_agent_answer(
    operation: Callable[[WorkflowObserver, dict[str, object]], T],
    *, question: str, history: list[dict] | None, ui_context: dict | None,
    observer: WorkflowObserver | None = None,
) -> T:
    active = observer or answer_workflow_observer_from_environment()
    attributes: dict[str, object] = {}
    return active.observe(
        "chat", span_type="WORKFLOW",
        inputs={"question": question, "history": history, "ui_context": ui_context},
        attributes=attributes,
        operation=lambda: operation(active, attributes),
    )
