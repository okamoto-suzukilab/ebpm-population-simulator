"""Deterministic, region-independent knowledge for the Summary screen."""

from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class SummaryKnowledgeEntry:
    topic: str
    explanation: str
    checkpoints: tuple[str, ...]


SUMMARY_KNOWLEDGE: dict[str, SummaryKnowledgeEntry] = {
    "report": SummaryKnowledgeEntry(
        topic="まとめレポート",
        explanation=(
            "まとめレポートは、各分析画面から渡された情報を文章に整理した生成物です。"
            "レポートの文章自体を、個別の数値を確かめるための根拠として扱いません。"
        ),
        checkpoints=(
            "個別の値は、対応する分析画面の結果で確認してください。",
            "レポートの記述は、渡された材料の範囲で読み取ってください。",
        ),
    ),
    "provenance": SummaryKnowledgeEntry(
        topic="レポートの根拠",
        explanation=(
            "レポートには、利用できる場合に現状把握と4象限分析の解説、"
            "寄与度と標準化値の要約、重回帰分析の寄与度に関する解説が材料として渡されます。"
            "材料が空の場合もあるため、すべての項目が毎回含まれるとは限りません。"
        ),
        checkpoints=(
            "元の値や計算方法は、それぞれの分析画面で確認してください。",
            "生成された文章だけから、入力されていない根拠を補わないでください。",
        ),
    ),
    "policy": SummaryKnowledgeEntry(
        topic="施策の位置付け",
        explanation=(
            "レポートの施策は、渡された分析情報から検討するための候補です。"
            "実施可能性や因果効果を検証した結果ではなく、実施後の効果を保証しません。"
        ),
        checkpoints=(
            "個別の施策を判断する際は、元の分析結果と現地の条件を確認してください。",
            "モデル上の関連を施策の因果効果と断定しないでください。",
        ),
    ),
    "cross_screen": SummaryKnowledgeEntry(
        topic="画面横断の比較",
        explanation=(
            "分析画面によって、実測値、標準化値、係数、予測値などの尺度と単位が異なります。"
            "異なる画面の数値をそのまま大小比較することはできません。"
        ),
        checkpoints=(
            "比較する前に、各画面の値の定義と単位を確認してください。",
            "指標の意味と算出条件もそろえて解釈してください。",
        ),
    ),
}


_STRONG_PATTERNS: tuple[tuple[str, tuple[str, ...]], ...] = (
    ("provenance", (
        "レポートの根拠", "レポートの元データ", "レポートには何を使",
        "まとめの根拠", "レポートの材料",
    )),
    ("policy", (
        "施策の位置付け", "施策は効果を保証", "施策の効果は保証",
        "施策は必ず効", "施策は確実に効", "施策は候補",
    )),
    ("cross_screen", (
        "画面横断の比較", "画面ごとの数値を比較", "異なる画面の数値を比較",
        "画面間で数値を比較", "画面によって単位が違",
    )),
    ("report", (
        "まとめレポートとは", "まとめレポートって何", "まとめレポートはどう作",
        "レポートはどう作", "まとめ画面のレポートとは",
    )),
)

_INDIVIDUAL_SCOPE = re.compile(
    r"\d|[一二三四五六七八九十]+番目|"
    r"[一-龥ぁ-んァ-ヶー]{1,12}(?:都|道|府|県|市|区|町|村)(?:の|で|は|を)|"
    r"(?:この|その|選択した|表示された)(?:結果|数値|値|指標|施策|項目)|"
    r"(?:提案された|記載された)(?:施策|項目)"
)


def _normalise(question: str) -> str:
    return unicodedata.normalize("NFKC", question).strip().lower()


def classify_summary_strong_knowledge_topic(question: str) -> str | None:
    """Select explicit general questions, leaving individual results to capabilities."""
    text = _normalise(question)
    if _INDIVIDUAL_SCOPE.search(text):
        return None
    for topic, patterns in _STRONG_PATTERNS:
        if any(pattern in text for pattern in patterns):
            return topic
    return None


def classify_summary_weak_knowledge_topic(question: str) -> str | None:
    """Signal an ambiguous topic without claiming it over result questions."""
    text = _normalise(question)
    for topic, terms in (
        ("provenance", ("根拠", "元データ", "材料")),
        ("policy", ("施策", "政策")),
        ("cross_screen", ("画面横断", "画面間", "異なる画面", "単位")),
        ("report", ("レポート", "まとめ")),
    ):
        if any(term in text for term in terms):
            return topic
    return None


def resolve_summary_knowledge(topic: str) -> SummaryKnowledgeEntry:
    try:
        return SUMMARY_KNOWLEDGE[topic]
    except KeyError as exc:
        raise ValueError(f"unsupported Summary knowledge topic: {topic}") from exc
