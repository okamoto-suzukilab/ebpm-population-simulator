"""Deterministic general knowledge for common Simulation questions."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class SimulationKnowledgeEntry:
    topic: str
    explanation: str
    checkpoints: tuple[str, ...]


SIMULATION_KNOWLEDGE: dict[str, SimulationKnowledgeEntry] = {
    "overview": SimulationKnowledgeEntry(
        topic="シミュレーションとは",
        explanation=(
            "このシミュレーションは、説明変数または主成分の入力条件を仮に変えたとき、"
            "重回帰モデルの予測値がどのように変わるかを計算するwhat-if試算です。"
        ),
        checkpoints=(
            "変更前と変更後はいずれもモデル予測値です。",
            "実測値は変更前予測値との比較材料として別に表示されます。",
            "政策の因果効果や実現後の結果を保証するものではありません。",
        ),
    ),
    "before_after": SimulationKnowledgeEntry(
        topic="変更前・変更後の意味",
        explanation=(
            "変更前は現在条件での回帰モデル予測値、変更後は指定した変更を反映した試算値です。"
            "両者の差が予測変化量です。変更前の実測値そのものではありません。"
        ),
        checkpoints=(
            "変更前予測値と実測値を混同しないでください。",
            "差の単位は目的変数の表示単位で確認します。",
            "試算値は入力した条件の範囲で解釈します。",
        ),
    ),
    "inputs": SimulationKnowledgeEntry(
        topic="変更入力の意味",
        explanation=(
            "説明変数モードでは元の指標を割合または実数で変更し、主成分モードでは"
            "主成分スコアを偏差値または標準偏差に対する割合で変更します。"
        ),
        checkpoints=(
            "説明変数と主成分では変更値の尺度が異なります。",
            "標準偏差が0の変数や主成分は変更量を標準化できません。",
            "複数入力の予測変化量はモデル上で合算されます。",
        ),
    ),
    "caution": SimulationKnowledgeEntry(
        topic="シミュレーションの限界",
        explanation=(
            "予測値の改善は、指定した入力と現在の回帰モデルに基づく計算結果です。"
            "施策によって入力を実際に変えられることや、同じ効果が実現することは保証しません。"
        ),
        checkpoints=(
            "関連を表すモデルから因果効果を断定しないでください。",
            "現実的に実施可能な変更幅かを別途確認してください。",
            "モデル外の要因や将来の構造変化は試算に含まれません。",
        ),
    ),
}


def classify_definite_knowledge_topic(question: str) -> str | None:
    text = question.strip().lower()
    if any(
        term in text
        for term in ("保証", "必ず", "因果", "政策効果", "結果どおり")
    ):
        return "caution"
    if any(
        term in text
        for term in (
            "シミュレーションとは",
            "シミュレーションって何",
            "what-ifとは",
            "what-ifって何",
            "何を表す",
        )
    ):
        return "overview"
    return None


def classify_weak_knowledge_topic(question: str) -> str | None:
    text = question.strip().lower()
    if any(term in text for term in ("before", "after", "変更前とは", "変更後とは", "変更前と変更後の意味")):
        return "before_after"
    if any(term in text for term in (
        "説明変数を変える", "主成分を動かす", "入力条件とは", "変更入力とは", "入力方法の違い"
    )):
        return "inputs"
    if any(term in text for term in ("限界", "注意")):
        return "caution"
    return None


def resolve_simulation_knowledge(topic: str) -> SimulationKnowledgeEntry:
    try:
        return SIMULATION_KNOWLEDGE[topic]
    except KeyError as exc:
        raise ValueError(f"unsupported Simulation knowledge topic: {topic}") from exc
