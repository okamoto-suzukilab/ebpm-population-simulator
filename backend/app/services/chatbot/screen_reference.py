"""Resolve deictic screen references such as「このタブ」to the open screen.

The frontend already sends the open screen in ``ui_context``. Retrieval and the
manual prompt need that screen spelled out in Japanese, otherwise a question
like「このタブの役割を教えて」carries no retrievable subject at all.
"""

from __future__ import annotations

from app.services.chatbot.labels import SCREEN_LABELS, SCREEN_LABELS_NUMBERED

_DEICTIC_REFERENCES = (
    "このタブ",
    "この画面",
    "このページ",
    "この分析",
    "こちらのタブ",
    "こちらの画面",
    "本タブ",
    "本画面",
    "今のタブ",
    "今の画面",
    "現在のタブ",
    "現在の画面",
    "開いているタブ",
    "開いている画面",
)


def screen_label(screen: str | None, *, numbered: bool = False) -> str | None:
    """Return the user-facing screen name, or ``None`` for an unknown key."""

    if not isinstance(screen, str):
        return None
    labels = SCREEN_LABELS_NUMBERED if numbered else SCREEN_LABELS
    return labels.get(screen.strip().lower())


def mentions_current_screen(message: str) -> bool:
    """Report whether the question points at the screen the user is on."""

    if not isinstance(message, str):
        return False
    return any(reference in message for reference in _DEICTIC_REFERENCES)


def expand_query_with_screen(message: str, screen: str | None) -> str:
    """Name the open screen in the embedding query so「このタブ」retrieves it."""

    label = screen_label(screen)
    if label is None or not mentions_current_screen(message):
        return message
    return f"{label}タブ {message}"


def describe_open_screen(screen: str | None) -> str:
    """Build the prompt line that tells the model which screen is open."""

    label = screen_label(screen, numbered=True)
    if label is None:
        return ""
    return (
        f"\nユーザーは現在『{label}』の画面を開いています。"
        "質問中の「このタブ」「この画面」はこの画面を指します。\n"
    )
