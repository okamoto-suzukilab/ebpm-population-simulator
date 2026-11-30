"""Deterministic general knowledge for common Impact questions."""

from __future__ import annotations

import unicodedata
from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class ImpactKnowledgeEntry:
    topic: str
    explanation: str
    checkpoints: tuple[str, ...]


IMPACT_KNOWLEDGE: dict[str, ImpactKnowledgeEntry] = {
    "multiple_regression": ImpactKnowledgeEntry(
        topic="重回帰分析とは",
        explanation=(
            "重回帰分析は、1つの目的変数と複数の説明変数の関連を同時に表す統計モデルです。"
            "この画面では、人口に関する率を目的変数、PCAに使用した項目を説明変数として、"
            "どの項目がモデル内でどの方向に関連するかを確認します。"
        ),
        checkpoints=(
            "係数の符号は、他の説明変数を一定としたときの関連方向です。",
            "係数の絶対値はモデル内の相対的な大きさとして読みます。",
            "重回帰分析だけで因果効果や施策効果は断定できません。",
        ),
    ),
    "coefficient": ImpactKnowledgeEntry(
        topic="偏回帰係数とは",
        explanation=(
            "偏回帰係数は、他の説明変数を一定としたときに、ある説明変数と目的変数が"
            "モデル内でどの方向・大きさで関連するかを表す値です。"
        ),
        checkpoints=(
            "正の係数は同方向、負の係数は逆方向の関連を表します。",
            "この画面の係数は、標準化値1単位あたりの%ポイントで表示します。",
            "係数が大きくても、その項目を変えれば目的変数が変わるとは断定できません。",
        ),
    ),
    "adjusted_r_squared": ImpactKnowledgeEntry(
        topic="自由度調整済み決定係数とは",
        explanation=(
            "自由度調整済み決定係数は、説明変数の数を考慮しながら、モデルが目的変数の"
            "ばらつきをどの程度説明しているかを見る指標です。"
        ),
        checkpoints=(
            "値が高いほど、現在データへの当てはまりが高いと読みます。",
            "将来データに対する予測精度を保証する指標ではありません。",
        ),
    ),
    "standardization": ImpactKnowledgeEntry(
        topic="標準化とは",
        explanation=(
            "標準化は、単位や桁の異なる説明変数を、平均と標準偏差を使って比較可能な尺度へ"
            "そろえる処理です。"
        ),
        checkpoints=(
            "この画面では係数を標準化値1単位あたりで表示します。",
            "元データの実数1単位あたりの変化とは区別して読みます。",
        ),
    ),
    "causality": ImpactKnowledgeEntry(
        topic="係数と因果関係",
        explanation=(
            "重回帰分析の係数は、他の説明変数を一定としたモデル内の関連を表します。"
            "係数だけから、ある項目を変えれば目的変数が変わるという因果関係は判断できません。"
        ),
        checkpoints=(
            "分析に含まれていない交絡要因が、係数に影響している可能性があります。",
            "因果関係の確認には、時間的な前後関係や介入・比較設計など別の根拠が必要です。",
        ),
    ),
}


def classify_impact_knowledge_question(question: str) -> str | None:
    normalised = unicodedata.normalize("NFKC", question).casefold().replace(" ", "")
    if any(
        phrase in normalised
        for phrase in (
            "じゅうかいき分析って何",
            "じゅうかいき分析とは",
            "重回帰分析って何",
            "重回帰分析とは",
            "重回帰分析は何",
        )
    ):
        return "multiple_regression"
    if any(
        phrase in normalised
        for phrase in ("偏回帰係数とは", "偏回帰係数って何", "変化域係数とは", "変化域計数とは")
    ):
        return "coefficient"
    if any(
        phrase in normalised
        for phrase in ("自由度調整済み決定係数とは", "決定係数とは", "決定係数って何")
    ):
        return "adjusted_r_squared"
    if any(phrase in normalised for phrase in ("標準化とは", "標準化って何")):
        return "standardization"
    if any(
        phrase in normalised
        for phrase in ("因果関係を判断", "因果関係がわか", "因果効果")
    ):
        return "causality"
    return None


def resolve_impact_knowledge(topic: str) -> ImpactKnowledgeEntry:
    try:
        return IMPACT_KNOWLEDGE[topic]
    except KeyError as exc:
        raise ValueError(f"unsupported Impact knowledge topic: {topic}") from exc
