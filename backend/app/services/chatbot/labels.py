"""Canonical user-facing names for chatbot answers and citations.

Internal screen keys remain valid for routing and evidence IDs, but must not be
shown to users. ``PCA`` remains valid as an academic term and in the existing
``PCAを実行`` button label; it is not a user-facing screen name.
"""

from __future__ import annotations


TOOL_NAME = "人口減少等対策シミュレーター"

SCREEN_LABELS = {
    "home": "データ読み込み",
    "overview": "現状把握",
    "pca": "主成分分析",
    "impact": "重回帰分析",
    "twodmap": "4象限分析",
    "simulation": "シミュレーション",
    "summary": "まとめ",
}

SCREEN_LABELS_NUMBERED = {
    "home": "(1)データ読み込み",
    "overview": "(2)現状把握",
    "pca": "(3)主成分分析",
    "impact": "(4)重回帰分析",
    "twodmap": "(5)4象限分析",
    "simulation": "(6)シミュレーション",
    "summary": "(7)まとめ",
}

FORBIDDEN_TERMS = (
    "Overview",
    "Impact",
    "TwoDMap",
    "2DMap",
    "Simulation",
    "Summary",
    "影響度分析",
    "二次元マップ",
)

USER_FACING_NAME_INSTRUCTION = (
    "画面名は「データ読み込み、現状把握、主成分分析、重回帰分析、4象限分析、"
    "シミュレーション、まとめ」の日本語正称だけを使い、英語の画面名、内部キー、"
    "関数名、内部データパスを回答に含めないでください。"
)

_FACT_NAMESPACE_SCREENS = {
    "overview": "overview",
    "pca": "pca",
    "pca-method": "pca",
    "impact": "impact",
    "twodmap": "twodmap",
    "simulation": "simulation",
}


def format_analysis_citation_label(screen: str, region: str | None) -> str:
    """Format one coarse, user-facing label for legacy analysis evidence."""

    screen_label = SCREEN_LABELS.get(screen, "分析")
    label = f"{screen_label}の結果"
    return f"{label} / {region.strip()}" if region and region.strip() else label


def format_fact_citation_label(fact_id: str) -> str:
    """Format a safe fallback label from a structured fact ID namespace."""

    namespace = fact_id.partition(":")[0]
    screen = _FACT_NAMESPACE_SCREENS.get(namespace)
    if screen is None:
        return "分析結果"
    return f"{SCREEN_LABELS[screen]}の結果"
