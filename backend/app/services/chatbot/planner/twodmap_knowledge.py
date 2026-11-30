"""Deterministic general knowledge for common TwoDMap questions."""

from __future__ import annotations

import unicodedata
from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class TwoDMapKnowledgeEntry:
    topic: str
    explanation: str
    checkpoints: tuple[str, ...]


TWODMAP_KNOWLEDGE: dict[str, TwoDMapKnowledgeEntry] = {
    "overview": TwoDMapKnowledgeEntry(
        topic="4象限分析とは",
        explanation=(
            "4象限分析は、各説明変数を横軸の地域内標準化値と、縦軸の目的変数への寄与度で配置し、"
            "現在の特徴とモデル上の関連方向を同時に整理する図です。"
        ),
        checkpoints=(
            "横軸0は県内平均相当、縦軸0は寄与度の正負の境界です。",
            "縦軸はImpact係数由来の関連であり、地域固有の因果効果ではありません。",
        ),
    ),
    "axes": TwoDMapKnowledgeEntry(
        topic="4象限の軸",
        explanation=(
            "横軸は説明変数の標準化値で、0より右は県内平均より高く、左は低いことを表します。"
            "縦軸は目的変数に対するImpact係数由来の寄与度で、上が正、下が負です。"
        ),
        checkpoints=(
            "横軸の単位は平均0・標準偏差1の標準化値です。",
            "縦軸の単位は標準化値1単位あたりの%ポイントです。",
        ),
    ),
    "causality": TwoDMapKnowledgeEntry(
        topic="4象限と因果関係",
        explanation=(
            "4象限の位置は現在値と統計モデル上の関連を整理したもので、変数を動かした施策効果を"
            "直接示すものではありません。"
        ),
        checkpoints=(
            "未観測の要因や変数間の関係が残るため、象限だけで施策を決定しません。",
            "施策検討には実行可能性、時系列、追加調査など別の根拠が必要です。",
        ),
    ),
}


def classify_twodmap_knowledge_question(question: str) -> str | None:
    text = unicodedata.normalize("NFKC", question).casefold().replace(" ", "")
    if any(term in text for term in ("4象限分析とは", "4象限って何", "四象限分析とは")):
        return "overview"
    if any(term in text for term in ("軸とは", "軸の意味", "横軸と縦軸", "x軸とy軸")):
        return "axes"
    if any(term in text for term in ("因果関係", "施策効果", "因果効果")):
        return "causality"
    return None


def resolve_twodmap_knowledge(topic: str) -> TwoDMapKnowledgeEntry:
    try:
        return TWODMAP_KNOWLEDGE[topic]
    except KeyError as exc:
        raise ValueError(f"unsupported TwoDMap knowledge topic: {topic}") from exc
