"""Resolve Overview scope and intent without calling a model."""

from __future__ import annotations

import unicodedata
from collections.abc import Sequence
from dataclasses import dataclass

import pandas as pd

from app.services.analysis.overview import TARGET_RATE_COLUMN_ORDER, build_overview_dataset
from app.services.chatbot.answer.intent import ScreenIntentRules
from app.services.chatbot.planner.overview_knowledge import classify_overview_knowledge_topic


METRIC_SUBJECT_PREFIX = "metric:"
ALL_METRICS = "scope:all"
METRIC_VALUES = "metric_values"
COMPARE_DIFF = "compare_diff"
AVAILABLE_ANALYSES = "available_analyses"
NEXT_ANALYSIS = "next_analysis"

_VALUE_TERMS = ("値", "いくつ", "偏差値", "順位", "何位", "平均との差", "平均と比べ")
_LIST_TERMS = ("一覧", "全部", "まとめて", "どの指標", "指標は")
# 「より」は「より詳しく」などにも現れ、比較地域が未選択だと不要な clarification を招くので含めない。
_COMPARISON_TERMS = ("比較", "違い", "違う", "差", "比べ")
# 「偏差値」「平均との差」の「差」を地域比較と誤認しないよう、判定前に取り除く。
_NON_REGION_COMPARISON_PHRASES = ("平均との差", "平均と比べ", "平均と比較", "平均より", "偏差")
_REASON_TERMS = ("なぜ", "理由", "どうして", "要因", "原因", "背景")
_OVERVIEW_STRATEGIES = frozenset({"factual", "interpretive", "clarification"})

OVERVIEW_INTENT_RULES = ScreenIntentRules(
    classify_definite_topic=classify_overview_knowledge_topic,
    classify_weak_topic=None,
    comparison_strategies=_OVERVIEW_STRATEGIES,
    screen_strategies=_OVERVIEW_STRATEGIES,
)


@dataclass(frozen=True, slots=True)
class OverviewScope:
    region: str | None
    compare_region: str | None
    metric_names: tuple[str, ...]
    region_names: tuple[str, ...]
    precondition_code: str | None = None


@dataclass(frozen=True, slots=True)
class OverviewAnswerIntent:
    strategy: str
    subject_ids: tuple[str, ...] = ()
    requested_roles: tuple[str, ...] = ()
    fast_path_capability: str | None = None
    clarification_code: str | None = None
    mentioned_names: tuple[str, ...] = ()
    is_reason_question: bool = False


def _blank_to_none(value: str | None) -> str | None:
    text = str(value or "").strip()
    return text or None


def normalise_overview_question(question: str) -> str:
    return unicodedata.normalize("NFKC", question).strip()


def find_mentioned_metrics(text: str) -> tuple[str, ...]:
    return tuple(name for name in TARGET_RATE_COLUMN_ORDER if name in text)


def is_region_comparison_question(text: str) -> bool:
    remainder = text
    for phrase in _NON_REGION_COMPARISON_PHRASES:
        remainder = remainder.replace(phrase, "")
    return any(term in remainder for term in _COMPARISON_TERMS)


def resolve_inherited_metric(subject: str, metric_names: Sequence[str]) -> str | None:
    matches = tuple(name for name in metric_names if subject in (name, name.removesuffix("率")))
    return matches[0] if len(matches) == 1 else None


def resolve_overview_scope(
    dataframe: pd.DataFrame | None,
    *,
    region: str | None,
    compare_region: str | None,
) -> OverviewScope:
    """Validate UI selections against the current DataFrame only."""

    if dataframe is None:
        return OverviewScope(None, None, (), (), "missing_data")
    try:
        dataset = build_overview_dataset(dataframe)
    except ValueError:
        return OverviewScope(None, None, (), (), "missing_data")
    region_names = tuple(str(name) for name in dataset["regions"])
    metric_names = tuple(str(name) for name in dataset["metrics"])
    selected_region = _blank_to_none(region)
    if selected_region is None or selected_region not in region_names:
        return OverviewScope(None, None, metric_names, region_names, "missing_region")
    selected_compare_region = _blank_to_none(compare_region)
    if selected_compare_region not in region_names or selected_compare_region == selected_region:
        selected_compare_region = None
    if not metric_names:
        return OverviewScope(selected_region, selected_compare_region, (), region_names, "missing_rate_metrics")
    return OverviewScope(selected_region, selected_compare_region, metric_names, region_names)


def _clarification(code: str, names: tuple[str, ...] = ()) -> OverviewAnswerIntent:
    return OverviewAnswerIntent("clarification", clarification_code=code, mentioned_names=names)


def resolve_overview_answer_intent(question: str, *, scope: OverviewScope) -> OverviewAnswerIntent:
    """Detect preconditions and the three deterministic fast paths."""

    if scope.precondition_code is not None:
        return _clarification(scope.precondition_code)
    text = normalise_overview_question(question)
    is_comparison = is_region_comparison_question(text) or bool(
        scope.compare_region and scope.compare_region in text
    )
    other_regions = tuple(
        name for name in scope.region_names
        if name in text and name not in (scope.region, scope.compare_region)
    )
    if other_regions:
        return _clarification(
            "compare_region_mismatch" if is_comparison else "region_mismatch", other_regions
        )
    mentioned = find_mentioned_metrics(text)
    unavailable = tuple(name for name in mentioned if name not in scope.metric_names)
    if unavailable:
        return _clarification("unknown_metric", unavailable)
    subject_ids = tuple(f"{METRIC_SUBJECT_PREFIX}{name}" for name in mentioned)
    is_reason_question = any(term in text for term in _REASON_TERMS)
    if is_comparison:
        if scope.compare_region is None:
            return _clarification("missing_compare_region")
        if len(mentioned) == 1 and not is_reason_question:
            return OverviewAnswerIntent(
                "factual", subject_ids, (COMPARE_DIFF,),
                fast_path_capability="get_overview_compare_diff",
            )
        return OverviewAnswerIntent(
            "interpretive", subject_ids, (COMPARE_DIFF,), is_reason_question=is_reason_question
        )
    if not is_reason_question:
        if len(mentioned) == 1 and any(term in text for term in _VALUE_TERMS):
            return OverviewAnswerIntent(
                "factual", subject_ids, (METRIC_VALUES,),
                fast_path_capability="get_overview_region_metric",
            )
        if not mentioned and any(term in text for term in _LIST_TERMS):
            return OverviewAnswerIntent(
                "factual", (ALL_METRICS,), (METRIC_VALUES,),
                fast_path_capability="get_overview_metric_summary",
            )
    return OverviewAnswerIntent("interpretive", subject_ids, (), is_reason_question=is_reason_question)

