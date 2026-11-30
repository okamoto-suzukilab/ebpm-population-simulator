"""Narrow, server-verifiable conversation state extraction."""

from __future__ import annotations

import re
from dataclasses import dataclass
from collections.abc import Sequence

from app.services.chatbot.answer.models import ChatTurn


_SUBJECT_RE = re.compile(r"^〈([^〉]{1,50})〉について、")
_CLARIFICATION_MARKERS = (
    "どの内容", "どの説明変数", "確認しますか", "どちらを", "どの指標", "比較地域を選択",
    "地域を選択してください", "目的変数を確認してください", "ファイルをアップロードしてください",
)


@dataclass(frozen=True, slots=True)
class ConversationContext:
    previous_was_clarification: bool
    previous_subject: str | None


def read_conversation_context(history: Sequence[ChatTurn]) -> ConversationContext:
    """Read only the last assistant turn, never user-authored inferred state."""

    if not history or history[-1].role != "assistant":
        return ConversationContext(False, None)
    content = history[-1].content.strip()
    subject_match = _SUBJECT_RE.match(content)
    return ConversationContext(
        previous_was_clarification=any(marker in content for marker in _CLARIFICATION_MARKERS),
        previous_subject=subject_match.group(1).strip() if subject_match else None,
    )
