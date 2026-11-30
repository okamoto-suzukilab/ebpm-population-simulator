"""Public answer orchestration API."""

from typing import Any

from app.services.chatbot.answer.models import AnswerTrace, ChatAnswer, ChatTurn, UiContext


def answer(**kwargs: Any) -> ChatAnswer:
    """Import the pipeline at call time so leaf answer modules stay acyclic."""

    from app.services.chatbot.answer.pipeline import answer as run_answer

    return run_answer(**kwargs)

__all__ = ["AnswerTrace", "ChatAnswer", "ChatTurn", "UiContext", "answer"]
