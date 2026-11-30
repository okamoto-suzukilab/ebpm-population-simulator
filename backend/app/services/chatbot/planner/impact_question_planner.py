"""Turn one Impact question into a validated operation plan."""

from __future__ import annotations

import re
import unicodedata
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
from app.services.chatbot.planner.validation import validate_operation_plan
from app.services.llm.client import chat_completion
from app.services.llm.model_policy import DEFAULT_MODEL


PlannerCompletion = Callable[..., str]

_QUESTION_TERM_ALIASES = {
    "変化域計数": "偏回帰係数",
    "変化域係数": "偏回帰係数",
    "偏回帰計数": "偏回帰係数",
}


def _normalise(value: str | None) -> str | None:
    if value is None:
        return None
    stripped = value.strip()
    return stripped or None


def _normalise_question(value: str) -> str:
    normalised = unicodedata.normalize("NFKC", value)
    for source, replacement in _QUESTION_TERM_ALIASES.items():
        normalised = normalised.replace(source, replacement)
    return normalised


def _is_target_scope_only(question: str, target: str) -> bool:
    compact = question.replace(" ", "").rstrip("?？。!！")
    return compact in {
        f"{target}に関する質問",
        f"{target}に関する質問をしたい",
        f"{target}に関して質問したい",
        f"{target}について質問",
        f"{target}について質問したい",
        f"{target}について知りたい",
        f"{target}について聞きたい",
    }


def _clarification_result(
    *,
    region: str | None,
    issue: QuestionPlanningIssue,
    registry: CapabilityRegistry,
) -> QuestionPlanningResult:
    plan = OperationPlan(
        screen=PlannerScreen.IMPACT,
        region=region,
        operations=(Operation(action=OperationAction.CLARIFY),),
    )
    validation = validate_operation_plan(plan, registry)
    if not validation.valid or not validation.capability_names:
        raise ValueError("Impact clarification capability is not executable")
    return QuestionPlanningResult(
        status=QuestionPlanningStatus.NEEDS_CLARIFICATION,
        plan=plan,
        capability_names=validation.capability_names,
        issues=(issue,),
    )


def _ready_result(
    plan: OperationPlan,
    registry: CapabilityRegistry,
) -> QuestionPlanningResult | None:
    validation = validate_operation_plan(plan, registry)
    if not validation.valid or not validation.capability_names:
        return None
    return QuestionPlanningResult(
        status=QuestionPlanningStatus.READY,
        plan=plan,
        capability_names=validation.capability_names,
    )


def _deterministic_result(
    question: str,
    *,
    target: str,
    region: str | None,
    available_features: Sequence[str],
    registry: CapabilityRegistry,
) -> QuestionPlanningResult | None:
    normalised = _normalise_question(question)
    target_select = Operation(action="select", object="target", values=(target,))
    rank_terms = (
        "上位",
        "大きい係数",
        "影響が大きい",
        "寄与が大きい",
        "一番効いて",
        "最も効いて",
        "一番大き",
        "最も大き",
        "最大",
    )
    if any(word in normalised for word in rank_terms):
        limits = {
            int(value)
            for value in re.findall(r"上位\s*([1-9]\d*)\s*(?:項目|変数|件)?", normalised)
        }
        if len(limits) > 1:
            return None
        is_single = any(
            word in normalised
            for word in ("一番効いて", "最も効いて", "一番大き", "最も大き", "最大")
        )
        limit = next(iter(limits), 1 if is_single else 5)
        if limit > 50:
            return None
        return _ready_result(
            OperationPlan(
                screen="impact",
                region=region,
                operations=(
                    target_select,
                    Operation(action="rank", metric="coefficient", limit=limit),
                ),
                knowledge_types=("analysis_result", "interpretation_rule"),
            ),
            registry,
        )
    if any(word in normalised for word in ("決定係数", "当てはまり", "モデル概要", "結果の概要")):
        return _ready_result(
            OperationPlan(
                screen="impact",
                region=region,
                operations=(
                    target_select,
                    Operation(action="summarize", object="target"),
                ),
                knowledge_types=("analysis_result", "analysis_method"),
            ),
            registry,
        )
    mentioned_features = tuple(
        feature
        for feature in dict.fromkeys(item.strip() for item in available_features if item.strip())
        if feature in normalised
    )
    if (
        len(mentioned_features) == 1
        and any(word in normalised for word in ("係数", "符号", "方向", "標準化"))
    ):
        return _ready_result(
            OperationPlan(
                screen="impact",
                region=region,
                operations=(
                    target_select,
                    Operation(action="select", object="feature", values=mentioned_features),
                    Operation(
                        action="explain",
                        object="feature",
                        aspects=("coefficient", "direction", "standardization", "caution"),
                    ),
                ),
                knowledge_types=("analysis_result", "interpretation_rule"),
            ),
            registry,
        )
    return None


def plan_impact_question(
    *,
    api_key: str,
    question: str,
    current_target: str | None,
    current_region: str | None = None,
    available_features: Sequence[str] = (),
    history: Sequence[Mapping[str, object]] = (),
    model: str = DEFAULT_MODEL,
    completion: PlannerCompletion = chat_completion,
    registry: CapabilityRegistry = DEFAULT_CAPABILITY_REGISTRY,
) -> QuestionPlanningResult:
    """Create a bounded executable plan for one Impact question."""

    if not isinstance(question, str) or not question.strip():
        raise ValueError("質問を入力してください。")
    normalised_question = question.strip()
    if len(normalised_question) > MAX_QUESTION_LENGTH:
        raise ValueError(f"質問は{MAX_QUESTION_LENGTH}文字以内で入力してください。")
    target = _normalise(current_target)
    region = _normalise(current_region)
    if target is None:
        return _clarification_result(
            region=region,
            issue=QuestionPlanningIssue(
                code="missing_target",
                detail="Impact画面で目的変数を選択してください。",
            ),
            registry=registry,
        )

    deterministic = _deterministic_result(
        normalised_question,
        target=target,
        region=region,
        available_features=available_features,
        registry=registry,
    )
    if deterministic is not None:
        return deterministic
    if _is_target_scope_only(_normalise_question(normalised_question), target):
        return _clarification_result(
            region=region,
            issue=QuestionPlanningIssue(
                code="target_scope_only",
                detail=f"目的変数「{target}」について確認する内容を選んでください。",
            ),
            registry=registry,
        )

    try:
        goal = plan_question_goal(
            api_key=api_key,
            question=normalised_question,
            context=GoalPlanningContext(
                screen="impact",
                region=region,
                target=target,
                subjects=tuple(
                    PlanningSubject(f"feature:{feature}", feature)
                    for feature in dict.fromkeys(
                        str(item).strip() for item in available_features
                    )
                    if feature
                ),
                evidence_roles=(
                    EvidenceRole("target_summary", "モデルの当てはまりと目的変数の概要"),
                    EvidenceRole("top_coefficients", "係数の絶対値が大きい説明変数の順位"),
                    EvidenceRole("feature_detail", "特定説明変数の係数、方向、標準化、注意点"),
                ),
            ),
            history=history,
            model=model,
            completion=completion,
        )
        if goal.strategy not in {GoalStrategy.FACTUAL, GoalStrategy.INTERPRETIVE}:
            raise GoalPlanningError("unsupported_strategy")
    except GoalPlanningError as exc:
        return _clarification_result(
            region=region,
            issue=QuestionPlanningIssue(
                code=str(exc),
                detail="質問の目的または必要な根拠を安全に確定できませんでした。",
            ),
            registry=registry,
        )

    operations: list[Operation] = [
        Operation(action="select", object="target", values=(target,))
    ]
    if goal.evidence_roles == ("target_summary",) and not goal.subject_ids:
        operations.append(Operation(action="summarize", object="target"))
    elif goal.evidence_roles == ("top_coefficients",) and not goal.subject_ids:
        operations.append(Operation(action="rank", metric="coefficient", limit=5))
    elif goal.evidence_roles == ("feature_detail",) and len(goal.subject_ids) == 1 \
            and goal.subject_ids[0].startswith("feature:"):
        operations.extend((
            Operation(
                action="select",
                object="feature",
                values=(goal.subject_ids[0].split(":", 1)[1],),
            ),
            Operation(
                action="explain",
                object="feature",
                aspects=("coefficient", "direction", "standardization", "caution"),
            ),
        ))
    else:
        return _clarification_result(
            region=region,
            issue=QuestionPlanningIssue(
                code="invalid_goal_combination",
                detail="質問に必要なImpact根拠を一意に確定できませんでした。",
            ),
            registry=registry,
        )
    result = _ready_result(
        OperationPlan(
            screen="impact",
            region=region,
            operations=tuple(operations),
            knowledge_types=("analysis_result", "interpretation_rule"),
        ),
        registry,
    )
    if result is None:
        return _clarification_result(
            region=region,
            issue=QuestionPlanningIssue("invalid_plan", "実行可能なImpact計画へ変換できませんでした。"),
            registry=registry,
        )
    return result
