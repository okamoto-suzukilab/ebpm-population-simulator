"""Detect questions that refer to results from other analysis screens."""

from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass

from app.services.chatbot.labels import SCREEN_LABELS
from app.services.chatbot.router import _EXPLICIT_OPERATION


@dataclass(frozen=True, slots=True)
class CrossScreenReference:
    current_screen: str
    referenced_screens: tuple[str, ...]


_SCREEN_ALIASES = {
    "overview": ("現状把握", "偏差値レーダー", "人口ピラミッド"),
    "pca": ("主成分", "pca"),
    "impact": ("重回帰", "回帰係数", "偏回帰"),
    "twodmap": ("4象限", "四象限"),
    "simulation": ("シミュレーション", "試算"),
}
_JOIN_WORDS = ("合わせ", "比べ", "整合", "一致", "矛盾", "共通", "両方", "総合", "横断")
_PCA = re.compile(r"(?<![a-z0-9_])pca(?![a-z0-9_])")
_TRIAL = re.compile(r"試算(?!値)")


def _mentions_screen(text: str, screen: str) -> bool:
    for alias in _SCREEN_ALIASES[screen]:
        if alias == "pca" and _PCA.search(text):
            return True
        if alias == "試算" and _TRIAL.search(text):
            return True
        if alias not in {"pca", "試算"} and alias in text:
            return True
    return False


def detect_cross_screen_reference(question: str, current_screen: str) -> CrossScreenReference | None:
    """Find references to other screens in analysis questions only."""
    if current_screen not in _SCREEN_ALIASES:
        return None

    text = unicodedata.normalize("NFKC", question).casefold().strip()
    if not text or any(word in text for word in _EXPLICIT_OPERATION):
        return None

    referenced = tuple(
        screen for screen in SCREEN_LABELS
        if screen != current_screen and screen in _SCREEN_ALIASES and _mentions_screen(text, screen)
    )
    if not referenced or (len(referenced) == 1 and not any(word in text for word in _JOIN_WORDS)):
        return None

    return CrossScreenReference(current_screen=current_screen, referenced_screens=referenced)
