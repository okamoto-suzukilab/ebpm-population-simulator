"""Plan semantic answer goals without exposing execution operations to a model."""

from __future__ import annotations

import json
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from enum import StrEnum

from pydantic import BaseModel, ConfigDict, ValidationError

from app.services.llm.client import chat_completion
from app.services.llm.model_policy import DEFAULT_MODEL
from app.services.llm.prompt_registry import PromptContract, register_prompt


GOAL_PLANNER_PROMPT = register_prompt(PromptContract(
    name="chatbot.goal_planner.v1",
    system_prompt=(
        "あなたは分析アプリの利用者の質問を、高水準の回答目的へ分類します。"
        "JSONオブジェクトだけを返してください。実行手順、ツール名、数値、地域、目的変数を作らないでください。"
        "subject_idsとevidence_rolesは入力のallow_listにある値だけを使います。"
        "表現が完全一致しなくてもlabelとaliasesから同じ対象を判断してください。"
        "『なぜ』『理由』『効いている』『意味』は原則interpretive、値だけの確認はfactual、"
        "操作方法はguidance、次の比較候補はnext_candidatesです。"
        "会話履歴は文脈としてのみ使い、現在のallow_listにない対象は選ばないでください。"
        "必要な根拠を特定できなければclarificationにしてください。"
    ),
    max_tokens=400,
    temperature=0.0,
    response_format={"type": "json_object"},
))


GoalCompletion = Callable[..., str]


class GoalStrategy(StrEnum):
    FACTUAL = "factual"
    INTERPRETIVE = "interpretive"
    GUIDANCE = "guidance"
    NEXT_CANDIDATES = "next_candidates"
    CLARIFICATION = "clarification"
    OUT_OF_SCOPE = "out_of_scope"


@dataclass(frozen=True, slots=True)
class PlanningSubject:
    subject_id: str
    label: str
    aliases: tuple[str, ...] = ()


@dataclass(frozen=True, slots=True)
class EvidenceRole:
    role_id: str
    description: str


@dataclass(frozen=True, slots=True)
class GoalPlanningContext:
    screen: str
    region: str | None
    target: str | None
    subjects: tuple[PlanningSubject, ...]
    evidence_roles: tuple[EvidenceRole, ...]


@dataclass(frozen=True, slots=True)
class QuestionGoal:
    strategy: GoalStrategy
    subject_ids: tuple[str, ...]
    evidence_roles: tuple[str, ...]


class GoalPlanningError(ValueError):
    """A model response could not be admitted through the goal interface."""


class _GoalPayload(BaseModel):
    model_config = ConfigDict(extra="forbid")

    strategy: GoalStrategy
    subject_ids: list[str]
    evidence_roles: list[str]


def _conversation_payload(
    history: Sequence[Mapping[str, object]],
) -> list[dict[str, str]]:
    turns: list[dict[str, str]] = []
    for turn in history[-6:]:
        role = str(turn.get("role") or "").strip()
        content = str(turn.get("content") or "").strip()
        if role in {"user", "assistant"} and content:
            turns.append({"role": role, "content": content[:2_000]})
    return turns


def _planner_request(
    question: str,
    context: GoalPlanningContext,
    history: Sequence[Mapping[str, object]],
) -> str:
    return json.dumps({
        "current_context": {
            "screen": context.screen,
            "region": context.region,
            "target": context.target,
        },
        "question": question,
        "conversation": _conversation_payload(history),
        "allow_list": {
            "subject_ids": [
                {
                    "id": subject.subject_id,
                    "label": subject.label,
                    "aliases": list(subject.aliases),
                }
                for subject in context.subjects
            ],
            "evidence_roles": [
                {"id": role.role_id, "description": role.description}
                for role in context.evidence_roles
            ],
        },
        "output_schema": {
            "strategy": [strategy.value for strategy in GoalStrategy],
            "subject_ids": ["allow_list.subject_ids[].id"],
            "evidence_roles": ["allow_list.evidence_roles[].id"],
        },
    }, ensure_ascii=False, separators=(",", ":"))


def plan_question_goal(
    *,
    api_key: str,
    question: str,
    context: GoalPlanningContext,
    history: Sequence[Mapping[str, object]] = (),
    model: str = DEFAULT_MODEL,
    completion: GoalCompletion = chat_completion,
) -> QuestionGoal:
    """Return a validated semantic goal whose IDs all came from server state."""

    if not isinstance(api_key, str) or not api_key.strip():
        raise ValueError("APIキーが無効です。")
    if not isinstance(question, str) or not question.strip():
        raise ValueError("質問を入力してください。")
    raw = completion(
        api_key=api_key,
        model=model,
        prompt=GOAL_PLANNER_PROMPT,
        user_prompt=_planner_request(question.strip(), context, history),
    )
    try:
        decoded = json.loads(raw)
        payload = _GoalPayload.model_validate(decoded)
    except (json.JSONDecodeError, TypeError, ValidationError) as exc:
        raise GoalPlanningError("invalid_response") from exc

    allowed_subjects = {subject.subject_id for subject in context.subjects}
    unknown_subjects = set(payload.subject_ids) - allowed_subjects
    if unknown_subjects:
        raise GoalPlanningError("unknown_subject")
    allowed_roles = {role.role_id for role in context.evidence_roles}
    unknown_roles = set(payload.evidence_roles) - allowed_roles
    if unknown_roles:
        raise GoalPlanningError("unknown_evidence_role")
    if len(payload.subject_ids) != len(set(payload.subject_ids)):
        raise GoalPlanningError("duplicate_subject")
    if len(payload.evidence_roles) != len(set(payload.evidence_roles)):
        raise GoalPlanningError("duplicate_evidence_role")
    if payload.strategy in {GoalStrategy.FACTUAL, GoalStrategy.INTERPRETIVE} and not payload.evidence_roles:
        raise GoalPlanningError("missing_evidence_role")
    return QuestionGoal(
        strategy=payload.strategy,
        subject_ids=tuple(payload.subject_ids),
        evidence_roles=tuple(payload.evidence_roles),
    )
