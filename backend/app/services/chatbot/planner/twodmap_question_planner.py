"""Turn one TwoDMap question into a validated deterministic plan."""

from __future__ import annotations

import re
import unicodedata
from collections.abc import Callable, Mapping, Sequence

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
from app.services.chatbot.planner.question_planner import (
    MAX_QUESTION_LENGTH,
    QuestionPlanningIssue,
    QuestionPlanningResult,
    QuestionPlanningStatus,
)
from app.services.chatbot.planner.twodmap_capabilities import QUADRANTS
from app.services.chatbot.planner.validation import validate_operation_plan
from app.services.llm.client import chat_completion
from app.services.llm.model_policy import DEFAULT_MODEL


_QUADRANT_ALIASES = {
    "強み×機会": "強み×機会",
    "右上": "強み×機会",
    "①右上": "強み×機会",
    "弱み×機会": "弱み×機会",
    "左上": "弱み×機会",
    "②左上": "弱み×機会",
    "弱み×脅威": "弱み×脅威",
    "左下": "弱み×脅威",
    "③左下": "弱み×脅威",
    "強み×脅威": "強み×脅威",
    "右下": "強み×脅威",
    "④右下": "強み×脅威",
}
_TRAILING_UNIT_RE = re.compile(r"\s*[\(（][^\(\)（）]{1,12}[\)）]\s*$")
PlannerCompletion = Callable[..., str]


def _normalise(value: str | None) -> str | None:
    text = str(value or "").strip()
    return text or None


def _clarification(
    *, region: str | None, code: str, detail: str, registry: CapabilityRegistry
) -> QuestionPlanningResult:
    plan = OperationPlan(
        screen=PlannerScreen.TWODMAP,
        region=region,
        operations=(Operation(action="clarify"),),
    )
    validation = validate_operation_plan(plan, registry)
    if not validation.valid or not validation.capability_names:
        raise ValueError("TwoDMap clarification capability is not executable")
    return QuestionPlanningResult(
        status=QuestionPlanningStatus.NEEDS_CLARIFICATION,
        plan=plan,
        capability_names=validation.capability_names,
        issues=(QuestionPlanningIssue(code=code, detail=detail),),
    )


def _ready(plan: OperationPlan, registry: CapabilityRegistry) -> QuestionPlanningResult:
    validation = validate_operation_plan(plan, registry)
    if not validation.valid or not validation.capability_names:
        raise ValueError("TwoDMap deterministic plan is not executable")
    return QuestionPlanningResult(
        status=QuestionPlanningStatus.READY,
        plan=plan,
        capability_names=validation.capability_names,
    )


def plan_twodmap_question(
    *,
    api_key: str,
    question: str,
    current_region: str | None,
    current_target: str | None,
    available_features: Sequence[str] = (),
    history: Sequence[Mapping[str, object]] = (),
    model: str = DEFAULT_MODEL,
    completion: PlannerCompletion = chat_completion,
    registry: CapabilityRegistry = DEFAULT_CAPABILITY_REGISTRY,
) -> QuestionPlanningResult:
    """Compile deterministic matches or an allow-listed semantic goal."""

    if not isinstance(question, str) or not question.strip():
        raise ValueError("質問を入力してください。")
    text = unicodedata.normalize("NFKC", question.strip())
    if len(text) > MAX_QUESTION_LENGTH:
        raise ValueError(f"質問は{MAX_QUESTION_LENGTH}文字以内で入力してください。")
    region = _normalise(current_region)
    target = _normalise(current_target)
    if region is None:
        return _clarification(
            region=None,
            code="missing_region",
            detail="4象限画面で地域を選択してください。",
            registry=registry,
        )
    if target is None:
        return _clarification(
            region=region,
            code="missing_target",
            detail="4象限画面で目的変数を選択してください。",
            registry=registry,
        )

    target_select = Operation(action="select", object="target", values=(target,))
    mentioned_quadrants = tuple(
        dict.fromkeys(value for alias, value in _QUADRANT_ALIASES.items() if alias in text)
    )
    if len(mentioned_quadrants) > 1:
        return _clarification(
            region=region,
            code="multiple_quadrants",
            detail="確認する象限を1つに絞ってください。",
            registry=registry,
        )

    features = tuple(dict.fromkeys(
        feature
        for item in available_features
        for feature in (str(item).strip(),)
        if feature and unicodedata.normalize("NFKC", feature) in text
    ))
    if len(features) == 1:
        requested_aspects: list[str] = []
        if any(term in text for term in ("座標", "軸", "横軸", "縦軸", "標準化値", "寄与度")):
            requested_aspects.append("coordinates")
        if "象限" in text or mentioned_quadrants:
            requested_aspects.append("quadrant")
        if "主成分" in text:
            requested_aspects.append("dominant_component")
        if not requested_aspects:
            requested_aspects.extend(("coordinates", "quadrant"))
        requested_aspects.append("caution")
        return _ready(
            OperationPlan(
                screen="twodmap",
                region=region,
                operations=(
                    target_select,
                    Operation(action="select", object="feature", values=features),
                    Operation(
                        action="explain",
                        object="feature",
                        aspects=tuple(requested_aspects),
                    ),
                ),
                knowledge_types=("analysis_result", "interpretation_rule"),
            ),
            registry,
        )

    if any(term in text for term in ("軸", "横軸", "縦軸", "境界")):
        return _ready(
            OperationPlan(
                screen="twodmap",
                region=region,
                operations=(
                    target_select,
                    Operation(action="summarize", object="twodmap_axes"),
                ),
                knowledge_types=("analysis_result", "interpretation_rule"),
            ),
            registry,
        )

    if len(mentioned_quadrants) == 1:
        quadrant = mentioned_quadrants[0]
        return _ready(
            OperationPlan(
                screen="twodmap",
                region=region,
                operations=(
                    target_select,
                    Operation(action="select", object="quadrant", values=(quadrant,)),
                    Operation(action="filter", object="quadrant"),
                ),
                knowledge_types=("analysis_result", "interpretation_rule"),
            ),
            registry,
        )
    if text.replace(" ", "").rstrip("?？。!！") in {
        "この結果について質問したい",
        "4象限分析について質問したい",
    }:
        return _clarification(
            region=region,
            code="missing_subject",
            detail=f"{region}の{target}について、軸・象限・説明変数のどれを確認するか指定してください。",
            registry=registry,
        )
    subjects = tuple(
        PlanningSubject(
            f"feature:{feature}",
            feature,
            tuple(dict.fromkeys((feature, _TRAILING_UNIT_RE.sub("", feature).strip()))),
        )
        for feature in dict.fromkeys(str(item).strip() for item in available_features)
        if feature
    ) + tuple(
        PlanningSubject(f"quadrant:{quadrant}", quadrant, tuple(
            alias for alias, value in _QUADRANT_ALIASES.items() if value == quadrant
        ))
        for quadrant in QUADRANTS
    )
    try:
        goal = plan_question_goal(
            api_key=api_key,
            question=text,
            context=GoalPlanningContext(
                screen="twodmap",
                region=region,
                target=target,
                subjects=subjects,
                evidence_roles=(
                    EvidenceRole("axes", "4象限の横軸と縦軸の意味"),
                    EvidenceRole("feature_position", "説明変数の座標、象限、主成分"),
                    EvidenceRole("quadrant_points", "指定象限に含まれる説明変数"),
                ),
            ),
            history=history,
            model=model,
            completion=completion,
        )
        if goal.strategy not in {GoalStrategy.FACTUAL, GoalStrategy.INTERPRETIVE}:
            raise GoalPlanningError("unsupported_strategy")
    except GoalPlanningError as exc:
        return _clarification(
            region=region,
            code=str(exc),
            detail=f"{region}の{target}について、軸・象限・説明変数のどれを確認するか指定してください。",
            registry=registry,
        )

    operations = [target_select]
    if goal.evidence_roles == ("axes",) and not goal.subject_ids:
        operations.append(Operation(action="summarize", object="twodmap_axes"))
    elif goal.evidence_roles == ("feature_position",) and len(goal.subject_ids) == 1 \
            and goal.subject_ids[0].startswith("feature:"):
        operations.extend((
            Operation(action="select", object="feature", values=(goal.subject_ids[0].split(":", 1)[1],)),
            Operation(
                action="explain",
                object="feature",
                aspects=("coordinates", "quadrant", "dominant_component", "caution"),
            ),
        ))
    elif goal.evidence_roles == ("quadrant_points",) and len(goal.subject_ids) == 1 \
            and goal.subject_ids[0].startswith("quadrant:"):
        operations.extend((
            Operation(action="select", object="quadrant", values=(goal.subject_ids[0].split(":", 1)[1],)),
            Operation(action="filter", object="quadrant"),
        ))
    else:
        return _clarification(
            region=region,
            code="invalid_goal_combination",
            detail="質問に必要な4象限の根拠を一意に確定できませんでした。",
            registry=registry,
        )
    return _ready(OperationPlan(
        screen="twodmap",
        region=region,
        operations=tuple(operations),
        knowledge_types=("analysis_result", "interpretation_rule"),
    ), registry)
