"""Compile PCA questions into validated operation plans."""

from __future__ import annotations

import re
import unicodedata
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from enum import StrEnum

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
from app.services.chatbot.planner.pca_knowledge import (
    classify_pca_knowledge_question,
)
from app.services.chatbot.planner.validation import validate_operation_plan
from app.services.llm.client import chat_completion
from app.services.llm.model_policy import DEFAULT_MODEL


MAX_QUESTION_LENGTH = 2_000
_REGION_RE = re.compile(r"[一-龥ぁ-んァ-ヶー]{1,12}(?:都|道|府|県|市|区|町|村)")


PlannerCompletion = Callable[..., str]


class QuestionPlanningStatus(StrEnum):
    READY = "ready"
    NEEDS_CLARIFICATION = "needs_clarification"


@dataclass(frozen=True, slots=True)
class QuestionPlanningIssue:
    """Safe diagnostic returned to the orchestration layer."""

    code: str
    detail: str


@dataclass(frozen=True, slots=True)
class QuestionPlanningResult:
    """A validated plan plus deterministic execution targets.

    ``plan`` is always valid for ``registry``.  When planning fails, it targets
    the registered PCA clarification capability instead of carrying invalid or
    partially parsed model output forward.
    """

    status: QuestionPlanningStatus
    plan: OperationPlan
    capability_names: tuple[str, ...]
    issues: tuple[QuestionPlanningIssue, ...] = ()
    answer_strategy: str | None = None
    subject_ids: tuple[str, ...] = ()
    evidence_roles: tuple[str, ...] = ()

    @property
    def ready(self) -> bool:
        return self.status is QuestionPlanningStatus.READY


def _normalise_region(region: str | None) -> str | None:
    if region is None:
        return None
    value = region.strip()
    return value or None


def _clarification_result(
    *,
    status: QuestionPlanningStatus,
    region: str | None,
    issues: tuple[QuestionPlanningIssue, ...],
    registry: CapabilityRegistry,
) -> QuestionPlanningResult:
    plan = OperationPlan(
        screen=PlannerScreen.PCA,
        region=region,
        operations=(Operation(action=OperationAction.CLARIFY),),
    )
    validation = validate_operation_plan(plan, registry)
    if not validation.valid or not validation.capability_names:
        raise ValueError("PCA clarification capability is not executable")
    return QuestionPlanningResult(
        status=status,
        plan=plan,
        capability_names=validation.capability_names,
        issues=issues,
    )


def _deterministic_knowledge_result(
    question: str,
    *,
    region: str | None,
    registry: CapabilityRegistry,
) -> QuestionPlanningResult | None:
    aspect = classify_pca_knowledge_question(question)
    if aspect is None:
        return None
    plan = OperationPlan(
        screen=PlannerScreen.PCA,
        region=region,
        operations=(
            Operation(
                action=OperationAction.EXPLAIN,
                object="pca_method",
                aspects=(aspect,),
            ),
        ),
        knowledge_types=("analysis_method",),
    )
    validation = validate_operation_plan(plan, registry)
    if not validation.valid or not validation.capability_names:
        return None
    return QuestionPlanningResult(
        status=QuestionPlanningStatus.READY,
        plan=plan,
        capability_names=validation.capability_names,
    )


def _deterministic_component_result(
    question: str,
    *,
    region: str | None,
    registry: CapabilityRegistry,
) -> QuestionPlanningResult | None:
    """Resolve explicit single-component result requests without an LLM."""

    normalised = unicodedata.normalize("NFKC", question)
    components = {
        int(value)
        for value in (
            *re.findall(r"(?i)(?<![A-Za-z0-9])PC\s*([1-9]\d*)", normalised),
            *re.findall(r"第\s*([1-9]\d*)\s*主成分", normalised),
        )
    }
    if len(components) != 1:
        return None
    component = next(iter(components))

    wants_top_features = "混合比率" in normalised and "上位" in normalised
    wants_variance = "寄与率" in normalised
    wants_region_score = "偏差値" in normalised
    if not any((wants_top_features, wants_variance, wants_region_score)):
        return None
    if wants_region_score and (wants_top_features or wants_variance):
        return None

    operations: list[Operation] = []
    if wants_region_score:
        if region is None or unicodedata.normalize("NFKC", region) not in normalised:
            return None
        operations.append(
            Operation(
                action=OperationAction.SELECT,
                object="region",
                values=(region,),
            )
        )
    operations.append(
        Operation(
            action=OperationAction.SELECT,
            object="pca_component",
            values=(component,),
        )
    )

    if wants_top_features:
        limits = {
            int(value)
            for value in re.findall(
                r"上位\s*([1-9]\d*)\s*(?:項目|変数|特徴量|件)?",
                normalised,
            )
        }
        if len(limits) != 1:
            return None
        limit = next(iter(limits))
        if limit > 50:
            return None
        operations.append(
            Operation(
                action=OperationAction.RANK,
                metric="mixing_ratio",
                limit=limit,
            )
        )
    if wants_variance:
        operations.append(
            Operation(
                action=OperationAction.EXPLAIN,
                object="pca_component",
                aspects=("variance",),
            )
        )
    if wants_region_score:
        operations.append(
            Operation(
                action=OperationAction.EXPLAIN,
                object="region",
                aspects=("score",),
            )
        )

    plan = OperationPlan(
        screen=PlannerScreen.PCA,
        region=region,
        operations=tuple(operations),
        knowledge_types=("analysis_result",),
    )
    validation = validate_operation_plan(plan, registry)
    if not validation.valid or not validation.capability_names:
        return None
    return QuestionPlanningResult(
        status=QuestionPlanningStatus.READY,
        plan=plan,
        capability_names=validation.capability_names,
    )


def plan_pca_question(
    *,
    api_key: str,
    question: str,
    current_region: str | None = None,
    available_components: Sequence[int] = (),
    history: Sequence[Mapping[str, object]] = (),
    model: str = DEFAULT_MODEL,
    completion: PlannerCompletion = chat_completion,
    registry: CapabilityRegistry = DEFAULT_CAPABILITY_REGISTRY,
) -> QuestionPlanningResult:
    """Create a bounded, executable plan for one PCA question.

    The API key is passed directly to the injected completion boundary and is
    never stored on the result, in module state, or in the prompt.
    """

    if not isinstance(question, str) or not question.strip():
        raise ValueError("質問を入力してください。")
    normalised_question = question.strip()
    if len(normalised_question) > MAX_QUESTION_LENGTH:
        raise ValueError(f"質問は{MAX_QUESTION_LENGTH}文字以内で入力してください。")
    normalised_region = _normalise_region(current_region)
    mentioned_regions = tuple(dict.fromkeys(_REGION_RE.findall(normalised_question)))
    if normalised_region and mentioned_regions and mentioned_regions != (normalised_region,):
        return _clarification_result(
            status=QuestionPlanningStatus.NEEDS_CLARIFICATION,
            region=normalised_region,
            issues=(QuestionPlanningIssue(
                code="region_mismatch",
                detail="主成分分析画面で選択中の地域と質問の対象地域が一致しません。",
            ),),
            registry=registry,
        )

    deterministic = _deterministic_knowledge_result(
        normalised_question,
        region=normalised_region,
        registry=registry,
    )
    if deterministic is not None:
        return deterministic

    deterministic = _deterministic_component_result(
        normalised_question,
        region=normalised_region,
        registry=registry,
    )
    if deterministic is not None:
        return deterministic

    try:
        mentioned_components = {
            int(value)
            for value in (
                *re.findall(r"(?i)(?<![A-Za-z0-9])PC\s*([1-9]\d*)", normalised_question),
                *re.findall(r"第\s*([1-9]\d*)\s*主成分", normalised_question),
            )
        }
        component_numbers = tuple(dict.fromkeys(
            int(number) for number in (*available_components, *sorted(mentioned_components))
            if isinstance(number, int) and not isinstance(number, bool) and number > 0
        ))
        goal = plan_question_goal(
            api_key=api_key,
            question=normalised_question,
            context=GoalPlanningContext(
                screen="pca",
                region=normalised_region,
                target=None,
                subjects=tuple(
                    PlanningSubject(
                        f"component:{number}",
                        f"PC{number}",
                        (f"第{number}主成分", f"主成分{number}"),
                    )
                    for number in component_numbers
                ),
                evidence_roles=(
                    EvidenceRole("screen_summary", "主成分分析画面全体の条件、主要結果、注意"),
                    EvidenceRole("component_details", "主成分の寄与率、累積寄与率、ラベル、意味"),
                    EvidenceRole("top_features", "主成分の混合比率上位の説明変数"),
                    EvidenceRole("region_score", "選択地域の主成分偏差値"),
                    EvidenceRole("component_count", "累積寄与率に基づく主成分数の判断材料"),
                    EvidenceRole("next_step", "PCA後に進める分析"),
                ),
            ),
            history=history,
            model=model,
            completion=completion,
        )
    except GoalPlanningError as exc:
        return _clarification_result(
            status=QuestionPlanningStatus.NEEDS_CLARIFICATION,
            region=normalised_region,
            issues=(
                QuestionPlanningIssue(
                    code=str(exc),
                    detail="質問の目的または必要なPCA根拠を安全に確定できませんでした。",
                ),
            ),
            registry=registry,
        )
    if goal.strategy is GoalStrategy.CLARIFICATION:
        return _clarification_result(
            status=QuestionPlanningStatus.NEEDS_CLARIFICATION,
            region=normalised_region,
            issues=(),
            registry=registry,
        )
    component_ids = tuple(
        int(subject_id.split(":", 1)[1])
        for subject_id in goal.subject_ids
        if subject_id.startswith("component:")
    )
    if len(component_ids) != len(goal.subject_ids):
        return _clarification_result(
            status=QuestionPlanningStatus.NEEDS_CLARIFICATION,
            region=normalised_region,
            issues=(QuestionPlanningIssue("invalid_subject", "PCAの対象を特定できませんでした。"),),
            registry=registry,
        )
    operations: list[Operation] = []
    roles = set(goal.evidence_roles)
    if roles == {"screen_summary"} and not component_ids:
        operations.extend((
            Operation(action="select", object="pca_screen", values=("current",)),
            Operation(action="summarize", object="pca_screen"),
        ))
    elif roles == {"component_count"} and not component_ids:
        operations.append(Operation(action="aggregate", metric="cumulative_variance"))
    elif roles == {"next_step"} and not component_ids:
        operations.append(Operation(action="recommend_next"))
    elif roles == {"region_score"} and len(component_ids) == 1 and normalised_region:
        operations.extend((
            Operation(action="select", object="region", values=(normalised_region,)),
            Operation(action="select", object="pca_component", values=component_ids),
            Operation(action="explain", object="region", aspects=("score",)),
        ))
    elif roles <= {"component_details", "top_features"} and roles and len(component_ids) == 1:
        operations.append(Operation(action="select", object="pca_component", values=component_ids))
        if "top_features" in roles:
            operations.append(Operation(action="rank", metric="mixing_ratio", limit=5))
        if "component_details" in roles:
            operations.append(Operation(
                action="explain", object="pca_component", aspects=("meaning", "variance", "label", "caution")
            ))
    elif roles == {"component_details"} and len(component_ids) == 2:
        operations.extend((
            Operation(action="select", object="pca_component", values=component_ids),
            Operation(action="compare", object="pca_component", values=component_ids),
        ))
    else:
        return _clarification_result(
            status=QuestionPlanningStatus.NEEDS_CLARIFICATION,
            region=normalised_region,
            issues=(QuestionPlanningIssue("invalid_goal_combination", "必要なPCA根拠を一意に確定できませんでした。"),),
            registry=registry,
        )
    plan = OperationPlan(
        screen="pca",
        region=normalised_region,
        operations=tuple(operations),
        knowledge_types=("analysis_result", "analysis_method"),
    )
    validation = validate_operation_plan(plan, registry)
    if not validation.valid or not validation.capability_names:
        issues = tuple(
            QuestionPlanningIssue(code=error.code, detail=error.detail)
            for error in validation.errors
        )
        if not issues:
            issues = (
                QuestionPlanningIssue(
                    code="no_executable_capability",
                    detail="実行できるPCA機能を特定できませんでした。",
                ),
            )
        return _clarification_result(
            status=QuestionPlanningStatus.NEEDS_CLARIFICATION,
            region=normalised_region,
            issues=issues,
            registry=registry,
        )

    return QuestionPlanningResult(
        status=QuestionPlanningStatus.READY,
        plan=plan,
        capability_names=validation.capability_names,
    )
