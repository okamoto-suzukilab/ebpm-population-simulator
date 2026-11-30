"""Compile one Overview question into a validated deterministic plan."""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass

from app.services.chatbot.planner.capabilities import CapabilityRegistry, DEFAULT_CAPABILITY_REGISTRY
from app.services.chatbot.planner.goal_planner import (
    EvidenceRole,
    GoalPlanningContext,
    GoalPlanningError,
    GoalStrategy,
    PlanningSubject,
    plan_question_goal,
)
from app.services.chatbot.planner.models import Operation, OperationPlan, PlannerScreen
from app.services.chatbot.planner.overview_question_intent import (
    ALL_METRICS,
    AVAILABLE_ANALYSES,
    COMPARE_DIFF,
    METRIC_SUBJECT_PREFIX,
    METRIC_VALUES,
    NEXT_ANALYSIS,
    OverviewAnswerIntent,
    OverviewScope,
    normalise_overview_question,
)
from app.services.chatbot.planner.question_planner import MAX_QUESTION_LENGTH
from app.services.chatbot.planner.validation import validate_operation_plan
from app.services.llm.client import chat_completion
from app.services.llm.model_policy import DEFAULT_MODEL


FAST_PATH = "fast_path"
_METRIC_ASPECTS = ("value", "mean_difference", "deviation_score", "rank")
_KNOWLEDGE_TYPES = ("analysis_result", "interpretation_rule")
_DEFAULT_ROLES_BY_STRATEGY = {
    GoalStrategy.GUIDANCE: (AVAILABLE_ANALYSES,),
    GoalStrategy.NEXT_CANDIDATES: (NEXT_ANALYSIS,),
}
PlannerCompletion = Callable[..., str]


@dataclass(frozen=True, slots=True)
class OverviewPlanningResult:
    planner_strategy: str | None
    answer_strategy: str
    plan: OperationPlan | None = None
    capability_names: tuple[str, ...] = ()
    subject_ids: tuple[str, ...] = ()
    evidence_roles: tuple[str, ...] = ()
    clarification_code: str | None = None

    @property
    def is_ready(self) -> bool:
        return self.plan is not None


def extract_metric_names(subject_ids: Sequence[str]) -> tuple[str, ...]:
    return tuple(
        subject_id.removeprefix(METRIC_SUBJECT_PREFIX)
        for subject_id in subject_ids
        if subject_id.startswith(METRIC_SUBJECT_PREFIX)
    )


def build_overview_planning_subjects(metric_names: Sequence[str]) -> tuple[PlanningSubject, ...]:
    return tuple(
        PlanningSubject(
            f"{METRIC_SUBJECT_PREFIX}{name}", name, tuple(dict.fromkeys((name, name.removesuffix("率"))))
        )
        for name in metric_names
    ) + (PlanningSubject(ALL_METRICS, "選択地域の全指標", ("すべての指標", "全体", "この地域の特徴")),)


def build_overview_evidence_roles(compare_region: str | None) -> tuple[EvidenceRole, ...]:
    compare_description = (
        f"UIで選択中の比較地域（{compare_region}）との差"
        if compare_region
        else "UIで選択中の比較地域との差（現在は未選択）"
    )
    return (
        EvidenceRole(METRIC_VALUES, "選択地域の指標値、偏差値、順位、平均との差"),
        EvidenceRole(COMPARE_DIFF, compare_description),
        EvidenceRole(
            AVAILABLE_ANALYSES,
            "この画面で確認できる分析（人口ピラミッド、県外転出状況、想定される原因、指標ランキングなど）と表示位置",
        ),
        EvidenceRole(NEXT_ANALYSIS, "次に確認すべき分析画面"),
    )


def build_overview_operations(
    *, roles: Sequence[str], metric_names: tuple[str, ...], scope: OverviewScope
) -> tuple[Operation, ...]:
    operations: list[Operation] = []

    def append_once(operation: Operation) -> None:
        if operation not in operations:
            operations.append(operation)

    if METRIC_VALUES in roles:
        if len(metric_names) == 1:
            append_once(Operation(action="select", object="metric", values=metric_names))
            append_once(Operation(action="explain", object="metric", aspects=_METRIC_ASPECTS))
        else:
            append_once(Operation(action="summarize", object="overview_metrics"))
    if COMPARE_DIFF in roles and scope.region and scope.compare_region:
        append_once(Operation(action="select", object="metric", values=metric_names or scope.metric_names))
        append_once(Operation(action="select", object="compare_region", values=(scope.compare_region,)))
        append_once(Operation(action="compare", values=(scope.region, scope.compare_region)))
    if AVAILABLE_ANALYSES in roles:
        append_once(Operation(action="summarize", object="overview_panels"))
    if NEXT_ANALYSIS in roles:
        append_once(Operation(action="recommend_next", object="overview_next_analysis"))
    return tuple(operations)


def _clarification(
    code: str,
    *,
    planner_strategy: str | None = None,
    subject_ids: tuple[str, ...] = (),
    evidence_roles: tuple[str, ...] = (),
) -> OverviewPlanningResult:
    return OverviewPlanningResult(
        planner_strategy, "clarification",
        subject_ids=subject_ids, evidence_roles=evidence_roles, clarification_code=code,
    )


def _ready(
    *,
    scope: OverviewScope,
    operations: tuple[Operation, ...],
    planner_strategy: str,
    answer_strategy: str,
    subject_ids: tuple[str, ...],
    evidence_roles: tuple[str, ...],
    registry: CapabilityRegistry,
) -> OverviewPlanningResult:
    plan = OperationPlan(
        screen=PlannerScreen.OVERVIEW,
        region=scope.region,
        operations=operations,
        knowledge_types=_KNOWLEDGE_TYPES,
    )
    validation = validate_operation_plan(plan, registry)
    if not validation.valid or not validation.capability_names:
        raise ValueError("Overview deterministic plan is not executable")
    return OverviewPlanningResult(
        planner_strategy, answer_strategy, plan, validation.capability_names, subject_ids, evidence_roles
    )


def plan_overview_question(
    *,
    api_key: str,
    question: str,
    intent: OverviewAnswerIntent,
    scope: OverviewScope,
    requested_strategy: str,
    history: Sequence[Mapping[str, object]] = (),
    model: str = DEFAULT_MODEL,
    completion: PlannerCompletion = chat_completion,
    registry: CapabilityRegistry = DEFAULT_CAPABILITY_REGISTRY,
) -> OverviewPlanningResult:
    """Use deterministic plans first and ask the goal planner only for open questions."""

    if not isinstance(question, str) or not question.strip():
        raise ValueError("質問を入力してください。")
    text = normalise_overview_question(question)
    if len(text) > MAX_QUESTION_LENGTH:
        raise ValueError(f"質問は{MAX_QUESTION_LENGTH}文字以内で入力してください。")
    if intent.strategy == "clarification" or scope.region is None:
        return _clarification(intent.clarification_code or "missing_region")
    # 「次に」「他に」は次の分析・次の順位・別の理由のどれも指しうるので、fast path を満たしても goal に解釈させる。
    if intent.fast_path_capability is not None and requested_strategy != "next_candidates":
        planning = _ready(
            scope=scope,
            operations=build_overview_operations(
                roles=intent.requested_roles,
                metric_names=extract_metric_names(intent.subject_ids),
                scope=scope,
            ),
            planner_strategy=FAST_PATH,
            answer_strategy="factual",
            subject_ids=intent.subject_ids,
            evidence_roles=intent.requested_roles,
            registry=registry,
        )
        if planning.capability_names != (intent.fast_path_capability,):
            raise ValueError("Overview fast path compiled to an unexpected capability")
        return planning
    return _plan_with_goal(
        api_key=api_key, text=text, intent=intent, scope=scope, history=history,
        model=model, completion=completion, registry=registry,
    )


def _plan_with_goal(
    *,
    api_key: str,
    text: str,
    intent: OverviewAnswerIntent,
    scope: OverviewScope,
    history: Sequence[Mapping[str, object]],
    model: str,
    completion: PlannerCompletion,
    registry: CapabilityRegistry,
) -> OverviewPlanningResult:
    try:
        goal = plan_question_goal(
            api_key=api_key,
            question=text,
            context=GoalPlanningContext(
                screen=PlannerScreen.OVERVIEW.value,
                region=scope.region,
                target=None,
                subjects=build_overview_planning_subjects(scope.metric_names),
                evidence_roles=build_overview_evidence_roles(scope.compare_region),
            ),
            history=history,
            model=model,
            completion=completion,
        )
    except GoalPlanningError as exc:
        return _clarification(str(exc))
    strategy = goal.strategy.value
    if goal.strategy is GoalStrategy.CLARIFICATION:
        return _clarification(
            "goal_clarification", planner_strategy=strategy,
            subject_ids=goal.subject_ids, evidence_roles=goal.evidence_roles,
        )
    if goal.strategy is GoalStrategy.OUT_OF_SCOPE:
        return OverviewPlanningResult(
            strategy, "out_of_scope", subject_ids=goal.subject_ids, evidence_roles=goal.evidence_roles
        )
    subject_ids = goal.subject_ids or intent.subject_ids
    roles = tuple(dict.fromkeys(
        goal.evidence_roles + intent.requested_roles + _DEFAULT_ROLES_BY_STRATEGY.get(goal.strategy, ())
    ))
    metric_names = extract_metric_names(subject_ids)
    if ALL_METRICS in subject_ids and metric_names:
        return _clarification(
            "invalid_goal_combination", planner_strategy=strategy,
            subject_ids=subject_ids, evidence_roles=roles,
        )
    if COMPARE_DIFF in roles and scope.compare_region is None:
        return _clarification(
            "missing_compare_region", planner_strategy=strategy,
            subject_ids=subject_ids, evidence_roles=roles,
        )
    operations = build_overview_operations(roles=roles, metric_names=metric_names, scope=scope)
    if not operations:
        return _clarification(
            "invalid_goal_combination", planner_strategy=strategy,
            subject_ids=subject_ids, evidence_roles=roles,
        )
    return _ready(
        scope=scope,
        operations=operations,
        planner_strategy=strategy,
        answer_strategy=strategy,
        subject_ids=subject_ids,
        evidence_roles=roles,
        registry=registry,
    )

