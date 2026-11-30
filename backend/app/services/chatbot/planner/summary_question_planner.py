"""Compile allow-listed Summary answer goals into deterministic operation plans."""

from __future__ import annotations

import unicodedata
from collections.abc import Sequence

from app.services.chatbot.planner.goal_planner import (
    EvidenceRole,
    GoalPlanningContext,
    GoalPlanningError,
    GoalStrategy,
    PlanningSubject,
    QuestionGoal,
)
from app.services.chatbot.planner.models import Operation, OperationPlan, PlannerScreen
from app.services.chatbot.planner.validation import validate_operation_plan
from app.services.chatbot.summary_sources import SummarySources


_ANALYSIS_STATUS = "analysis_status"
_TARGET_CROSSCHECK = "target_crosscheck"
_FEATURE_CROSSCHECK = "feature_crosscheck"
_OPEN_QUESTIONS = "open_questions"
_ROLE_TO_CAPABILITY = {
    _ANALYSIS_STATUS: "get_summary_analysis_status",
    _TARGET_CROSSCHECK: "get_summary_target_crosscheck",
    _FEATURE_CROSSCHECK: "get_summary_feature_crosscheck",
    _OPEN_QUESTIONS: "get_summary_open_questions",
}
_TARGET_PREFIX = "target:"
_FEATURE_PREFIX = "feature:"
_ALL_SCOPE = "scope:all"
_DEFAULT_FEATURE_LIMIT = 5
_STATUS_TERMS = ("終わって", "実行済み", "どの分析", "できている")
_OPEN_QUESTION_TERMS = ("未確認", "まだ見て", "次に何", "次は何")
_FEATURE_SCREEN_TERMS = ("重回帰", "4象限", "シミュレーション")
_TARGET_SCREEN_TERMS = ("現状", "重回帰", "シミュレーション")


def build_summary_planning_context(
    sources: SummarySources,
    impact_features: Sequence[str],
) -> GoalPlanningContext:
    """Build the current request's subject and evidence allow-lists."""

    subjects: list[PlanningSubject] = []
    if sources.target is not None:
        subjects.append(PlanningSubject(f"{_TARGET_PREFIX}{sources.target}", sources.target))
    if sources.status_of("impact").status == "ready":
        for feature in dict.fromkeys(impact_features):
            if not isinstance(feature, str) or not feature:
                raise ValueError("impact feature names must be nonempty strings")
            subjects.append(PlanningSubject(f"{_FEATURE_PREFIX}{feature}", feature))
    subjects.append(PlanningSubject(_ALL_SCOPE, "分析全体", ("全体", "すべての分析")))
    return GoalPlanningContext(
        screen=PlannerScreen.SUMMARY.value,
        region=sources.region,
        target=sources.target,
        subjects=tuple(subjects),
        evidence_roles=(
            EvidenceRole(_ANALYSIS_STATUS, "各分析画面の利用状態"),
            EvidenceRole(_TARGET_CROSSCHECK, "目的変数について現状把握・重回帰・試算を照合"),
            EvidenceRole(_FEATURE_CROSSCHECK, "説明変数について重回帰・4象限・試算を照合"),
            EvidenceRole(_OPEN_QUESTIONS, "未確認の分析と次に確認する画面"),
        ),
    )


def plan_summary_goal(
    goal: QuestionGoal,
    sources: SummarySources,
    impact_features: Sequence[str] = (),
) -> OperationPlan:
    """Accept only current subjects and map roles to executable Summary capabilities."""

    context = build_summary_planning_context(sources, impact_features)
    allowed_subjects = {item.subject_id for item in context.subjects}
    if any(item not in allowed_subjects for item in goal.subject_ids):
        raise GoalPlanningError("unknown_subject")
    if any(item not in _ROLE_TO_CAPABILITY for item in goal.evidence_roles):
        raise GoalPlanningError("unknown_evidence_role")
    if len(goal.subject_ids) != len(set(goal.subject_ids)):
        raise GoalPlanningError("duplicate_subject")
    if len(goal.evidence_roles) != len(set(goal.evidence_roles)):
        raise GoalPlanningError("duplicate_evidence_role")

    roles = list(goal.evidence_roles)
    if goal.strategy == GoalStrategy.NEXT_CANDIDATES and _OPEN_QUESTIONS not in roles:
        roles.append(_OPEN_QUESTIONS)
    features = tuple(
        item.removeprefix(_FEATURE_PREFIX)
        for item in goal.subject_ids if item.startswith(_FEATURE_PREFIX)
    )
    if (
        sources.region is None
        or goal.strategy in {GoalStrategy.CLARIFICATION, GoalStrategy.OUT_OF_SCOPE}
        or not roles
        or (features and _FEATURE_CROSSCHECK not in roles)
        or (_TARGET_CROSSCHECK in roles and sources.target is None)
        or (
            _FEATURE_CROSSCHECK in roles
            and (sources.target is None or sources.status_of("impact").status != "ready")
        )
    ):
        raise GoalPlanningError("invalid_goal_combination")

    operations: list[Operation] = []
    if _TARGET_CROSSCHECK in roles or _FEATURE_CROSSCHECK in roles:
        assert sources.target is not None
        operations.append(Operation(action="select", object="target", values=(sources.target,)))
    if features:
        operations.append(Operation(action="select", object="features", values=features))
    for role in roles:
        if role == _ANALYSIS_STATUS:
            operations.append(Operation(action="summarize", object="summary_analysis_status"))
        elif role == _TARGET_CROSSCHECK:
            operations.append(Operation(action="summarize", object="target"))
        elif role == _FEATURE_CROSSCHECK:
            operations.append(Operation(action="rank", metric="coefficient", limit=_DEFAULT_FEATURE_LIMIT))
        elif role == _OPEN_QUESTIONS:
            operations.append(Operation(action="recommend_next", object="summary_open_questions"))

    plan = OperationPlan(screen=PlannerScreen.SUMMARY, region=sources.region, operations=tuple(operations))
    validation = validate_operation_plan(plan)
    actual = {invocation.capability_name for invocation in validation.invocations}
    expected = {_ROLE_TO_CAPABILITY[role] for role in roles}
    if not validation.valid or actual != expected or len(validation.invocations) != len(expected):
        raise GoalPlanningError("invalid_goal_combination")
    return plan


def _is_feature_mentioned(
    name: str, text: str, feature_text: str, normalized_target: str | None,
) -> bool:
    # 目的変数名を除いた本文だけで判定すると、目的変数名を含む説明変数名（人口 ⊂ 人口密度）まで消えてしまう。
    if name in feature_text:
        return True
    return normalized_target is not None and normalized_target in name and name in text


def plan_summary_fast_path(
    question: str,
    sources: SummarySources,
    feature_names: Sequence[str],
) -> OperationPlan | None:
    """Plan only the four fixed question forms without invoking a model."""

    if sources.region is None:
        return None
    text = unicodedata.normalize("NFKC", question)
    normalized_target = unicodedata.normalize("NFKC", sources.target) if sources.target else None
    feature_text = text.replace(normalized_target, "") if normalized_target else text
    mentioned_features = tuple(
        name for name in dict.fromkeys(feature_names)
        if isinstance(name, str) and name
        and _is_feature_mentioned(unicodedata.normalize("NFKC", name), text, feature_text, normalized_target)
    )
    if len(mentioned_features) > 1:
        return None

    role: str | None = None
    subjects: tuple[str, ...] = ()
    if any(term in text for term in _STATUS_TERMS):
        role = _ANALYSIS_STATUS
    elif any(term in text for term in _OPEN_QUESTION_TERMS):
        role = _OPEN_QUESTIONS
    elif (
        len(mentioned_features) == 1
        and sources.target is not None
        and sources.status_of("impact").status == "ready"
        and any(term in text for term in _FEATURE_SCREEN_TERMS)
    ):
        role = _FEATURE_CROSSCHECK
        subjects = (f"{_FEATURE_PREFIX}{mentioned_features[0]}",)
    elif (
        normalized_target is not None
        and normalized_target in text
        and sum(term in text for term in _TARGET_SCREEN_TERMS) >= 2
        and all(
            sources.status_of(screen).status == "ready"
            for term, screen in (
                ("現状", "overview"),
                ("重回帰", "impact"),
                ("シミュレーション", "simulation"),
            )
            if term in text
        )
    ):
        role = _TARGET_CROSSCHECK
    if role is None:
        return None
    return plan_summary_goal(
        QuestionGoal(GoalStrategy.FACTUAL, subjects, (role,)), sources, feature_names,
    )
