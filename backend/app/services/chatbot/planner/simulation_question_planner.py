"""Compile a validated semantic Simulation goal into an operation plan."""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence

from app.services.chatbot.planner.capabilities import (
    CapabilityRegistry,
    DEFAULT_CAPABILITY_REGISTRY,
)
from app.services.chatbot.planner.models import (
    Operation,
    OperationAction,
    OperationPlan,
    PlannerScreen,
)
from app.services.chatbot.planner.goal_planner import (
    EvidenceRole,
    GoalPlanningContext,
    GoalPlanningError,
    GoalStrategy,
    PlanningSubject,
    plan_question_goal,
)
from app.services.chatbot.planner.question_planner import (
    MAX_QUESTION_LENGTH,
    QuestionPlanningIssue,
    QuestionPlanningResult,
    QuestionPlanningStatus,
)
from app.services.chatbot.planner.simulation_change_catalog import SimulationChangeCatalog
from app.services.chatbot.planner.simulation_question_intent import (
    AFTER,
    BEFORE_ACTUAL,
    BEFORE_PREDICTED,
    CHANGED_INPUTS,
    SimulationAnswerIntent,
    TOTAL_DELTA,
    resolve_simulation_answer_intent,
)
from app.services.chatbot.planner.validation import validate_operation_plan
from app.services.llm.client import chat_completion
from app.services.llm.model_policy import DEFAULT_MODEL


PlannerCompletion = Callable[..., str]

_SIMULATION_EVIDENCE_ROLES = (
    EvidenceRole("before_after", "変更前予測値、実測値、変更後試算値"),
    EvidenceRole("changed_inputs", "変更した入力、変更量、個別の予測変化量とモデル上の根拠"),
    EvidenceRole("prediction_delta", "目的変数の総予測変化量と方向"),
)


def _normalise(value: str | None) -> str | None:
    if value is None:
        return None
    stripped = value.strip()
    return stripped or None


def _clarification_result(
    *,
    region: str | None,
    issue: QuestionPlanningIssue,
    registry: CapabilityRegistry,
) -> QuestionPlanningResult:
    plan = OperationPlan(
        screen=PlannerScreen.SIMULATION,
        region=region,
        operations=(Operation(action=OperationAction.CLARIFY),),
    )
    validation = validate_operation_plan(plan, registry)
    if not validation.valid or not validation.capability_names:
        raise ValueError("Simulation clarification capability is not executable")
    return QuestionPlanningResult(
        status=QuestionPlanningStatus.NEEDS_CLARIFICATION,
        plan=plan,
        capability_names=validation.capability_names,
        issues=(issue,),
    )


def _expected_capabilities(roles: tuple[str, ...]) -> tuple[str, ...]:
    expected: list[str] = []
    if any(role in roles for role in (BEFORE_PREDICTED, BEFORE_ACTUAL, AFTER)):
        expected.append("get_simulation_before_after")
    if CHANGED_INPUTS in roles:
        expected.append("get_simulation_changed_inputs")
    if TOTAL_DELTA in roles:
        expected.append("get_simulation_prediction_delta")
    return tuple(expected)


def _planning_subjects(catalog: SimulationChangeCatalog) -> tuple[PlanningSubject, ...]:
    return (
        PlanningSubject("scope:all", "変更したすべての入力", ("変更内容", "全変更", "すべて")),
        *(
            PlanningSubject(target.change_id, target.canonical_name, target.aliases)
            for target in catalog.targets
        ),
    )


def _intent_from_goal(
    *,
    strategy: GoalStrategy,
    subject_ids: tuple[str, ...],
    evidence_roles: tuple[str, ...],
) -> SimulationAnswerIntent:
    roles: list[str] = []
    if "before_after" in evidence_roles:
        roles.extend((BEFORE_PREDICTED, BEFORE_ACTUAL, AFTER))
    if "changed_inputs" in evidence_roles:
        roles.append(CHANGED_INPUTS)
    if "prediction_delta" in evidence_roles:
        roles.append(TOTAL_DELTA)
    if strategy is GoalStrategy.INTERPRETIVE:
        if subject_ids and CHANGED_INPUTS not in roles:
            roles.append(CHANGED_INPUTS)
        if TOTAL_DELTA not in roles:
            roles.append(TOTAL_DELTA)
    return SimulationAnswerIntent(
        strategy=strategy.value,
        change_ids=subject_ids,
        requested_roles=tuple(dict.fromkeys(roles)),
    )


def _requires_semantic_planning(question: str, intent: SimulationAnswerIntent) -> bool:
    if intent.clarification_code is not None:
        return False
    if intent.strategy == "unresolved":
        return True
    return any(term in question for term in (
        "なぜ", "どうして", "理由", "効いて", "きいて", "影響が大き", "意味",
    ))


def plan_simulation_question(
    *,
    api_key: str,
    question: str,
    current_region: str | None,
    current_target: str | None,
    catalog: SimulationChangeCatalog | None = None,
    history: Sequence[Mapping[str, object]] = (),
    model: str = DEFAULT_MODEL,
    completion: PlannerCompletion = chat_completion,
    registry: CapabilityRegistry = DEFAULT_CAPABILITY_REGISTRY,
) -> QuestionPlanningResult:
    """Create the exact executable plan implied by a resolved question intent."""

    if not isinstance(question, str) or not question.strip():
        raise ValueError("質問を入力してください。")
    text = question.strip()
    if len(text) > MAX_QUESTION_LENGTH:
        raise ValueError(f"質問は{MAX_QUESTION_LENGTH}文字以内で入力してください。")
    region = _normalise(current_region)
    target = _normalise(current_target)
    if region is None or target is None:
        missing = "region" if region is None else "target"
        return _clarification_result(
            region=region,
            issue=QuestionPlanningIssue(
                code=f"missing_{missing}",
                detail="シミュレーション結果の地域と目的変数を確認してください。",
            ),
            registry=registry,
        )

    active_catalog = catalog or SimulationChangeCatalog(())
    intent = resolve_simulation_answer_intent(
        text,
        region=region,
        target=target,
        catalog=active_catalog,
    )
    if _requires_semantic_planning(text, intent):
        try:
            goal = plan_question_goal(
                api_key=api_key,
                question=text,
                context=GoalPlanningContext(
                    screen="simulation",
                    region=region,
                    target=target,
                    subjects=_planning_subjects(active_catalog),
                    evidence_roles=_SIMULATION_EVIDENCE_ROLES,
                ),
                history=history,
                model=model,
                completion=completion,
            )
            if goal.strategy not in {GoalStrategy.FACTUAL, GoalStrategy.INTERPRETIVE}:
                raise GoalPlanningError("unsupported_strategy")
            intent = _intent_from_goal(
                strategy=goal.strategy,
                subject_ids=goal.subject_ids,
                evidence_roles=goal.evidence_roles,
            )
        except GoalPlanningError as exc:
            return _clarification_result(
                region=region,
                issue=QuestionPlanningIssue(
                    code=str(exc),
                    detail="質問の目的または必要な根拠を安全に確定できませんでした。",
                ),
                registry=registry,
            )
    if intent.clarification_code is not None:
        return _clarification_result(
            region=region,
            issue=QuestionPlanningIssue(
                code=intent.clarification_code,
                detail="質問の変更対象または確認内容を確定できませんでした。",
            ),
            registry=registry,
        )

    operations: list[Operation] = [
        Operation(action="select", object="target", values=(target,))
    ]
    if any(
        role in intent.requested_roles
        for role in (BEFORE_PREDICTED, BEFORE_ACTUAL, AFTER)
    ):
        operations.append(Operation(action="summarize", object="simulation_result"))
    if CHANGED_INPUTS in intent.requested_roles:
        operations.extend((
            Operation(
                action="select",
                object="simulation_change",
                values=intent.change_ids,
            ),
            Operation(action="filter", object="simulation_change"),
        ))
    if TOTAL_DELTA in intent.requested_roles:
        operations.append(Operation(
            action="explain",
            object="prediction_delta",
            aspects=("delta", "direction", "prediction", "caution"),
        ))

    plan = OperationPlan(
        screen=PlannerScreen.SIMULATION,
        region=region,
        operations=tuple(operations),
        knowledge_types=("analysis_result", "interpretation_rule"),
    )
    validation = validate_operation_plan(plan, registry)
    expected = _expected_capabilities(intent.requested_roles)
    if not validation.valid or validation.capability_names != expected:
        return _clarification_result(
            region=region,
            issue=QuestionPlanningIssue(
                code="invalid_plan",
                detail="質問に必要な実行対象を安全に確定できませんでした。",
            ),
            registry=registry,
        )
    return QuestionPlanningResult(
        status=QuestionPlanningStatus.READY,
        plan=plan,
        capability_names=validation.capability_names,
        answer_strategy=intent.strategy,
        subject_ids=intent.change_ids,
        evidence_roles=intent.requested_roles,
    )
