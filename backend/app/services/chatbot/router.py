"""Deterministic routing for chatbot questions.

The router deliberately uses no model or external service.  Its result can be
used to decide which bounded evidence should be assembled before generation.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Literal


ChatIntent = Literal[
    "manual/how_to",
    "troubleshooting",
    "analysis_interpretation",
    "comparison",
    "simulation",
    "out_of_scope",
    "unknown",
]


@dataclass(frozen=True, slots=True)
class IntentRoute:
    intent: ChatIntent
    required_evidence: tuple[str, ...]
    needs_clarification: bool


_SCREEN_EVIDENCE = {
    "overview": "analysis:overview",
    "pca": "analysis:pca",
    "impact": "analysis:impact",
    "twodmap": "analysis:twodmap",
    "simulation": "analysis:simulation",
}

_SCREEN_ALIASES = {
    "概要": "overview",
    "主成分": "pca",
    "影響度": "impact",
    "二次元マップ": "twodmap",
    "4象限": "twodmap",
    "シミュレーション": "simulation",
}

_TROUBLESHOOTING = ("エラー", "失敗", "動かない", "できない", "表示されない", "開けない", "止まる", "不具合")
_SIMULATION = ("シミュレーション", "予測", "将来", "施策", "改善したら", "増やしたら", "減らしたら")
_COMPARISON = ("比較", "違い", "差", "どちら", "ランキング", "順位", "他の地域", "平均との差")
_INTERPRETATION = (
    "結果", "解釈", "意味", "読み方", "なぜ", "要因", "影響", "主成分", "pca", "偏差値", "寄与率", "係数", "象限",
)
_HOW_TO = ("使い方", "操作", "手順", "方法", "アップロード", "入力", "apiキー", "api key", "保存", "ダウンロード")
_EXPLICIT_OPERATION = ("使い方", "操作", "手順", "アップロード", "入力", "apiキー", "api key", "保存", "ダウンロード")
_SCREEN_ROLE = (
    "役割", "何をする", "何ができ", "何のため", "どんな画面", "どんなタブ",
    "何の画面", "何のタブ", "どういう画面", "どういうタブ", "何をするタブ",
)
_OUT_OF_SCOPE = ("天気", "ニュース", "株価", "為替", "料理", "翻訳", "雑談", "今日の日付")
_TARGET_TERMS = ("人口", "出生", "死亡", "転入", "転出", "高齢", "雇用", "所得", "地価", "婚姻", "保育")
_REGION_PATTERN = re.compile(r"[一-龥ぁ-んァ-ヶー]{1,12}?(?:都|道|府|県|市|区|町|村)")


def _contains_any(text: str, words: tuple[str, ...]) -> bool:
    return any(word in text for word in words)


def _normalise_screen(screen: str | None) -> str | None:
    if not screen:
        return None
    value = screen.strip().lower()
    return _SCREEN_ALIASES.get(value, value if value in _SCREEN_EVIDENCE else None)


def _analysis_evidence(screen: str | None) -> tuple[str, ...]:
    if screen:
        return (_SCREEN_EVIDENCE[screen],)
    return ("analysis:current_screen",)


def _analysis_needs_clarification(text: str, screen: str | None, *, comparison: bool = False) -> bool:
    regions = _REGION_PATTERN.findall(text)
    if comparison:
        region_is_missing = len(set(regions)) < 2 and not _contains_any(text, ("全地域", "地域間", "平均との差", "他の地域"))
    else:
        region_is_missing = not regions

    target_is_required = screen in {"impact", "twodmap", "simulation"}
    target_is_missing = target_is_required and not _contains_any(text, _TARGET_TERMS)
    return region_is_missing or target_is_missing


def route_intent(message: str, screen: str | None = None) -> IntentRoute:
    """Classify one message using stable, Japanese-first rules.

    An empty or non-string message is treated as unknown rather than raising so
    callers can ask the user to restate the question.
    """
    if not isinstance(message, str) or not message.strip():
        return IntentRoute("unknown", (), True)

    text = message.strip().lower()
    normalised_screen = _normalise_screen(screen)

    # Explicit failure language wins over feature names such as
    # "シミュレーションが動かない".
    if _contains_any(text, _TROUBLESHOOTING):
        evidence = ("documentation:troubleshooting",)
        if normalised_screen:
            evidence += (_SCREEN_EVIDENCE[normalised_screen],)
        return IntentRoute("troubleshooting", evidence, False)

    if _contains_any(text, _OUT_OF_SCOPE):
        return IntentRoute("out_of_scope", (), False)

    # Explicit operation language selects the manual even when a feature name
    # such as "PCA" or "シミュレーション" also appears.
    if _contains_any(text, _EXPLICIT_OPERATION):
        return IntentRoute("manual/how_to", ("documentation:manual",), False)

    # 「このタブの役割は」「何ができる画面ですか」は分析結果ではなくマニュアルで答える。
    if _contains_any(text, _SCREEN_ROLE):
        return IntentRoute("manual/how_to", ("documentation:manual",), False)

    if _contains_any(text, _SIMULATION):
        return IntentRoute(
            "simulation",
            _analysis_evidence("simulation"),
            _analysis_needs_clarification(text, "simulation"),
        )

    if _contains_any(text, _COMPARISON):
        return IntentRoute(
            "comparison",
            _analysis_evidence(normalised_screen),
            _analysis_needs_clarification(text, normalised_screen, comparison=True),
        )

    if _contains_any(text, _INTERPRETATION):
        return IntentRoute(
            "analysis_interpretation",
            _analysis_evidence(normalised_screen),
            _analysis_needs_clarification(text, normalised_screen),
        )

    if _contains_any(text, _HOW_TO):
        return IntentRoute("manual/how_to", ("documentation:manual",), False)

    return IntentRoute("unknown", (), True)
