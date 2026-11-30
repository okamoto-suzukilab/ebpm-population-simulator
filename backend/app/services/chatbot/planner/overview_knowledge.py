"""Deterministic general knowledge for common Overview terminology questions."""

from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass

from app.services.analysis.overview import TARGET_RATE_COLUMN_ORDER


@dataclass(frozen=True, slots=True)
class OverviewKnowledgeEntry:
    topic: str
    explanation: str
    checkpoints: tuple[str, ...]


OVERVIEW_KNOWLEDGE: dict[str, OverviewKnowledgeEntry] = {
    "deviation_score": OverviewKnowledgeEntry(
        topic="偏差値",
        explanation=(
            "偏差値は、現在アップロードされているデータの全地域の値を、平均が50、標準偏差が10になるよう"
            "換算した相対的な位置です。全国値や目標値ではありません。"
        ),
        checkpoints=(
            "値が大きいほど偏差値も高くなります。転出率や死亡率のように、値が大きいことが望ましくない指標でも同じ向きです。",
            "全地域で同じ値の指標は偏差値を算出できません。",
            "標準偏差は全地域を母集団とみなして計算しています。",
        ),
    ),
    "rank": OverviewKnowledgeEntry(
        topic="順位",
        explanation=(
            "順位は値の大きい順です。同じ値の地域は最も小さい順位を共有します"
            "（2地域が同じ値で2位なら、次は4位です）。"
        ),
        checkpoints=(
            "値が大きいことが望ましくない指標でも、値が大きいほど上位になります。",
            "値が欠損している地域は順位の対象外です。",
        ),
    ),
    "rate_denominator": OverviewKnowledgeEntry(
        topic="率の分母",
        explanation=(
            "率は、人口増減数・社会増減数・自然増減数・転入数・転出数・出生数・死亡数を、"
            "同じ地域の『人口』列で割った比率です。画面では100倍して%で表示します。"
        ),
        checkpoints=(
            "『人口』列が無いデータでは率を算出しません。",
            "人口が0の地域は率を算出しません。",
        ),
    ),
    "mean_difference": OverviewKnowledgeEntry(
        topic="平均との差",
        explanation="選択地域の値から、値が欠損していない全地域の単純平均を引いた差です。",
        checkpoints=(
            "人口で重み付けした平均ではありません。",
            "差も率と同じく%で表示します。",
        ),
    ),
    "compare_region": OverviewKnowledgeEntry(
        topic="比較地域",
        explanation=(
            "比較地域は、現状把握タブの比較地域セレクタ（初期表示『比較なし』）で選んだ1地域です。"
            "チャットから比較地域を変更することはできません。"
        ),
        checkpoints=(
            "比較地域を選ぶと、指標一覧表に比較地域の値と比較差が表示されます。",
            "地域間の差は記述統計であり、差の理由を示すものではありません。",
        ),
    ),
}

METRIC_DEFINITION_PREFIX = "metric_definition:"
_METRIC_MEANINGS = {
    "人口増減率": "人口増減は、一般に自然増減（出生と死亡の差）と社会増減（転入と転出の差）を合わせた人口の増減です。",
    "社会増減率": "社会増減は、一般に転入と転出の差による人口の増減です。",
    "自然増減率": "自然増減は、一般に出生と死亡の差による人口の増減です。",
    "転入率": "転入は、他の地域からその地域へ移り住んだ人の数です。",
    "転出率": "転出は、その地域から他の地域へ移り住んだ人の数です。",
    "出生率": "女性1人あたりの子どもの数を表す合計特殊出生率とは異なります。",
    "死亡率": "地域ごとの年齢構成の違いは調整していません。",
}


def _metric_definition_entry(metric: str) -> OverviewKnowledgeEntry:
    numerator = f"{metric.removesuffix('率')}数"
    return OverviewKnowledgeEntry(
        topic=metric,
        explanation=(
            f"{metric}は、データの『{numerator}』列を同じ地域の『人口』列で割った比率です。"
            f"{_METRIC_MEANINGS[metric]}"
        ),
        checkpoints=(
            "画面では100倍して%で表示します。",
            f"『{numerator}』列や『人口』列が無いデータ、人口が0の地域では算出しません。",
            "偏差値と順位は、値が大きいほど高くなります。値が大きいことが望ましいかどうかは指標によって異なります。",
        ),
    )


OVERVIEW_KNOWLEDGE.update({
    f"{METRIC_DEFINITION_PREFIX}{metric}": _metric_definition_entry(metric)
    for metric in TARGET_RATE_COLUMN_ORDER
})

_TERMS_BY_TOPIC = (
    ("rate_denominator", ("率の分母", "分母")),
    ("mean_difference", ("平均との差",)),
    ("compare_region", ("比較地域",)),
    ("deviation_score", ("偏差値",)),
    ("rank", ("順位",)),
)
_DEFINITION_SUFFIXES = ("とは", "って何", "ってなに", "の意味", "の定義", "の求め方", "の計算方法")
_EXPLANATION_REQUESTS = ("について教えて", "について説明して", "を説明して")
_REASON_TERMS = ("なぜ", "理由", "どうして", "要因", "原因")
_DIGIT_RE = re.compile(r"\d")


def _normalise(question: str) -> str:
    return unicodedata.normalize("NFKC", question).strip()


def classify_overview_knowledge_topic(question: str) -> str | None:
    text = _normalise(question)
    # 「偏差値38とは」のように個別値を含む質問は、用語説明ではなく分析結果の経路へ回す。
    if _DIGIT_RE.search(text) or any(term in text for term in _REASON_TERMS):
        return None
    if "分母" in text:
        return "rate_denominator"
    for metric in TARGET_RATE_COLUMN_ORDER:
        if any(f"{metric}{suffix}" in text for suffix in _DEFINITION_SUFFIXES):
            return f"{METRIC_DEFINITION_PREFIX}{metric}"
    mentions_metric = any(name in text for name in TARGET_RATE_COLUMN_ORDER)
    for topic, terms in _TERMS_BY_TOPIC:
        if any(f"{term}{suffix}" in text for term in terms for suffix in _DEFINITION_SUFFIXES):
            return topic
        if not mentions_metric and any(
            term in text and request in text for term in terms for request in _EXPLANATION_REQUESTS
        ):
            return topic
    return None


def resolve_overview_knowledge(topic: str) -> OverviewKnowledgeEntry:
    try:
        return OVERVIEW_KNOWLEDGE[topic]
    except KeyError as exc:
        raise ValueError(f"unsupported Overview knowledge topic: {topic}") from exc

