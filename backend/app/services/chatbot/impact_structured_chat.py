"""End-to-end structured question answering for the Impact screen."""

from __future__ import annotations

import json
from collections.abc import Callable, Mapping, Sequence
from typing import Any

from pydantic import ValidationError

from app.services.chatbot.context import (
    AnalysisSnapshot,
    context_version_for_snapshot,
    current_context_version,
    snapshot_analysis_state,
)
from app.services.chatbot.labels import (
    USER_FACING_NAME_INSTRUCTION,
    format_fact_citation_label,
)
from app.services.chatbot.planner.execution import (
    OperationPlanExecution,
    PlanExecutionError,
    execute_operation_plan,
)
from app.services.chatbot.planner.facts import (
    CapabilityFact,
    CapabilityFactPack,
    FactBuildError,
    build_capability_fact_pack,
)
from app.services.chatbot.planner.impact_capabilities import build_impact_capability_handlers
from app.services.chatbot.planner.impact_knowledge import (
    classify_impact_knowledge_question,
    resolve_impact_knowledge,
)
from app.services.chatbot.planner.impact_question_planner import plan_impact_question
from app.services.chatbot.planner.question_planner import QuestionPlanningResult
from app.services.chatbot.structured_answer import (
    StructuredAnswerDraft,
    parse_structured_answer,
    validate_structured_answer,
)
from app.services.llm.client import chat_completion
from app.services.llm.model_policy import DEFAULT_MODEL
from app.services.llm.prompt_registry import PromptContract, register_prompt


MAX_ANSWER_FACTS = 60

IMPACT_ANSWER_PROMPT = register_prompt(
    PromptContract(
        name="chatbot.impact.structured_answer.v1",
        system_prompt=(
            "あなたは重回帰分析画面の結果を説明します。指定されたJSONだけを返してください。"
            f"{USER_FACING_NAME_INSTRUCTION}"
            "各claims要素は独立した短い日本語文と、その文を直接裏付けるfact_idsを持ちます。"
            "提示されていないfact ID、目的変数、説明変数、数値を作らないでください。"
            "係数の数値を述べる文には、factのunitを一字一句そのまま含め、標準化された説明変数の尺度だと明記してください。"
            "係数は他の説明変数を一定とした統計モデル上の関連であり、因果効果や施策効果とは断定しないでください。"
            "正負は方向、絶対値はモデル内の相対的な大きさとして説明し、良し悪しに読み替えないでください。"
            "自由度調整済み決定係数は当てはまりであり、将来予測精度とは断定しないでください。"
            "caveatsはfactsのlimitationsだけを使い、必要十分な1〜5件のclaimを返してください。"
        ),
        max_tokens=900,
        temperature=0.0,
        response_format={"type": "json_object"},
    )
)


PlanningCallable = Callable[..., QuestionPlanningResult]
CompletionCallable = Callable[..., str]
SnapshotCallable = Callable[[], AnalysisSnapshot]
ContextVersionCallable = Callable[[], str]


def _base_response(answer: str, *, answer_mode: str) -> dict[str, Any]:
    return {
        "answer": answer,
        "sources": [],
        "citations": [],
        "caveats": [],
        "suggested_questions": [],
        "answer_mode": answer_mode,
        "context_version": None,
        "omitted_claim_count": 0,
    }


def _general_knowledge_response(topic: str) -> dict[str, Any]:
    entry = resolve_impact_knowledge(topic)
    checkpoints = "\n".join(f"- {item}" for item in entry.checkpoints)
    response = _base_response(
        f"{entry.explanation}\n\n確認ポイント：\n{checkpoints}",
        answer_mode="impact_general_guidance",
    )
    response["citations"] = [
        {
            "id": f"impact-method:knowledge:{topic}",
            "label": f"重回帰分析の一般知識 / {entry.topic}",
        }
    ]
    response["caveats"] = [
        "一般的な重回帰分析の説明であり、現在の分析結果を個別に断定するものではありません。"
    ]
    response["suggested_questions"] = [
        "偏回帰係数とは何ですか？",
        "自由度調整済み決定係数とは何ですか？",
        "係数から因果関係を判断できますか？",
    ]
    return response


def _available_targets(impact_result: Mapping[str, Any]) -> tuple[str, ...]:
    names: list[str] = []
    for field_name in ("targets", "derived_contributions"):
        block = impact_result.get(field_name)
        if isinstance(block, Mapping):
            names.extend(
                name
                for raw_name in block
                if (name := str(raw_name).strip())
            )
    return tuple(dict.fromkeys(names))


def _resolve_target(
    message: str,
    impact_result: Mapping[str, Any],
    current_target: str | None,
) -> str | None:
    targets = _available_targets(impact_result)
    raw_mentions = tuple(target for target in targets if target in message)
    mentioned = tuple(
        target
        for target in raw_mentions
        if not any(target != other and target in other for other in raw_mentions)
    )
    selected = str(current_target or "").strip()
    if selected:
        if selected not in targets or (mentioned and mentioned != (selected,)):
            return None
        return selected
    return mentioned[0] if len(mentioned) == 1 else None


def _available_features(
    impact_result: Mapping[str, Any],
    target: str | None,
) -> tuple[str, ...]:
    if target is None:
        return ()
    for field_name in ("targets", "derived_contributions"):
        targets = impact_result.get(field_name)
        if not isinstance(targets, Mapping):
            continue
        target_block = targets.get(target)
        if not isinstance(target_block, Mapping):
            continue
        contributions = (
            target_block.get("contributions")
            if field_name == "targets"
            else target_block
        )
        if not isinstance(contributions, Mapping):
            continue
        labels = contributions.get("labels")
        if isinstance(labels, (list, tuple)):
            return tuple(
                name for raw in labels if (name := str(raw).strip())
            )
    return ()


def _clarification_response(
    execution: OperationPlanExecution,
    *,
    context_version: str,
    targets: Sequence[str],
    selected_target: str | None = None,
    features: Sequence[str] = (),
) -> dict[str, Any]:
    response = _base_response(
        "確認する目的変数を質問文に含めてください。",
        answer_mode="impact_clarification",
    )
    for capability in execution.capabilities:
        if capability.capability_name != "request_impact_clarification" or not capability.records:
            continue
        question = capability.records[0].get("question")
        if isinstance(question, str) and question.strip():
            response["answer"] = question.strip()
        break
    if selected_target is not None:
        response["answer"] = f"{selected_target}について、どの内容を確認しますか？"
        response["suggested_questions"] = [
            f"{selected_target}で係数の絶対値が大きい説明変数を上位5件教えて",
            f"{selected_target}の自由度調整済み決定係数を教えて",
        ]
        if features:
            response["suggested_questions"].append(
                f"{selected_target}に対する{features[0]}の係数と符号を教えて"
            )
    else:
        response["suggested_questions"] = [
            f"{target}で係数の絶対値が大きい説明変数を上位5件教えて"
            for target in targets[:5]
        ]
    response["context_version"] = context_version
    return response


def _safe_execution_error(exc: PlanExecutionError, *, context_version: str) -> dict[str, Any]:
    cause = exc.__cause__
    message = str(cause) if isinstance(cause, ValueError) else ""
    if "目的変数" in message:
        answer = "指定した目的変数が現在の重回帰分析結果にありません。目的変数を確認してください。"
    elif "説明変数" in message:
        answer = "指定した説明変数が現在の重回帰分析結果にありません。説明変数を確認してください。"
    else:
        answer = "現在の重回帰分析結果から回答材料を準備できませんでした。目的変数と説明変数を確認してください。"
    response = _base_response(answer, answer_mode="impact_clarification")
    response["caveats"] = [exc.code]
    response["context_version"] = context_version
    return response


def _answer_request(
    question: str,
    planning: QuestionPlanningResult,
    fact_pack: CapabilityFactPack,
) -> str:
    return json.dumps(
        {
            "question": question,
            "operation_plan": planning.plan.model_dump(mode="json"),
            "facts": fact_pack.to_dict(),
            "response_schema": StructuredAnswerDraft.model_json_schema(),
            "required_response": {
                "context_version": fact_pack.context_version,
                "claims": [{"text": "factだけで裏付けられる短い文", "fact_ids": ["提示済みID"]}],
                "caveats": ["factsのlimitationsにある注意"],
                "suggested_questions": ["このfactsから続けて確認できる質問"],
            },
        },
        ensure_ascii=False,
        separators=(",", ":"),
    )


def _fact_label(fact: CapabilityFact) -> str:
    values = fact.values
    if fact.capability_name == "get_impact_target_summary":
        return f"{values.get('target')} / モデル概要"
    if fact.capability_name == "get_impact_top_coefficients":
        return f"{values.get('target')} / {values.get('feature')} / 係数第{values.get('rank')}位"
    if fact.capability_name == "get_impact_feature_detail":
        return f"{values.get('target')} / {values.get('feature')} / 係数"
    return format_fact_citation_label(fact.fact_id)


def _cited_facts(
    fact_pack: CapabilityFactPack,
    fact_ids: Sequence[str],
) -> tuple[CapabilityFact, ...]:
    by_id = {fact.fact_id: fact for fact in fact_pack.facts}
    return tuple(by_id[fact_id] for fact_id in fact_ids if fact_id in by_id)


def generate_impact_structured_answer(
    *,
    api_key: str,
    message: str,
    current_region: str | None = None,
    current_target: str | None = None,
    history: Sequence[Mapping[str, object]] = (),
    model: str = DEFAULT_MODEL,
    planner: PlanningCallable = plan_impact_question,
    planner_completion: CompletionCallable = chat_completion,
    completion: CompletionCallable = chat_completion,
    snapshotter: SnapshotCallable = snapshot_analysis_state,
    current_version: ContextVersionCallable = current_context_version,
) -> dict[str, Any]:
    """Plan, execute, ground, and assemble one Impact answer."""

    if not isinstance(api_key, str) or not api_key.strip():
        raise ValueError("APIキーが無効です。")
    if not isinstance(message, str) or not message.strip():
        raise ValueError("メッセージが空です。")

    normalised_message = message.strip()
    knowledge_topic = classify_impact_knowledge_question(normalised_message)
    if knowledge_topic is not None:
        return _general_knowledge_response(knowledge_topic)

    snapshot = snapshotter()
    if snapshot.impact_result is None:
        return _base_response(
            "重回帰分析が未実行のため回答できません。先にImpact分析を実行してください。",
            answer_mode="impact_structured",
        )
    context_version = context_version_for_snapshot(snapshot)
    targets = _available_targets(snapshot.impact_result)
    resolved_target = _resolve_target(normalised_message, snapshot.impact_result, current_target)
    available_features = _available_features(snapshot.impact_result, resolved_target)
    planning = planner(
        api_key=api_key,
        question=normalised_message,
        current_target=resolved_target,
        current_region=current_region,
        available_features=available_features,
        history=history,
        model=model,
        completion=planner_completion,
    )

    try:
        handlers = build_impact_capability_handlers(snapshot.impact_result)
        execution = execute_operation_plan(planning.plan, handlers)
    except PlanExecutionError as exc:
        return _safe_execution_error(exc, context_version=context_version)
    except ValueError:
        response = _base_response(
            "現在の重回帰分析結果を読み取れませんでした。分析を再実行してください。",
            answer_mode="impact_structured",
        )
        response["caveats"] = ["invalid_impact_result"]
        response["context_version"] = context_version
        return response

    if not planning.ready:
        return _clarification_response(
            execution,
            context_version=context_version,
            targets=targets,
            selected_target=resolved_target,
            features=available_features,
        )
    if tuple(item.capability_name for item in execution.capabilities) != planning.capability_names:
        response = _base_response(
            "質問の実行計画を安全に確認できなかったため、回答を控えました。もう一度質問してください。",
            answer_mode="impact_structured",
        )
        response["caveats"] = ["execution_target_mismatch"]
        response["context_version"] = context_version
        return response

    try:
        fact_pack = build_capability_fact_pack(
            execution,
            context_version=context_version,
            max_facts=MAX_ANSWER_FACTS,
        )
    except FactBuildError as exc:
        response = _base_response(
            "回答に必要な重回帰分析の根拠が上限または形式の条件を満たしませんでした。質問範囲を絞ってください。",
            answer_mode="impact_structured",
        )
        response["caveats"] = [exc.code]
        response["context_version"] = context_version
        return response

    if not fact_pack.facts:
        response = _base_response(
            "質問に対応する重回帰分析結果がありませんでした。対象を具体的にしてください。",
            answer_mode="impact_clarification",
        )
        response["context_version"] = context_version
        return response

    raw_answer = completion(
        api_key=api_key,
        model=model,
        prompt=IMPACT_ANSWER_PROMPT,
        user_prompt=_answer_request(normalised_message, planning, fact_pack),
    )
    try:
        draft = parse_structured_answer(raw_answer)
    except (TypeError, ValueError, ValidationError):
        response = _base_response(
            "回答の形式を安全に確認できませんでした。対象を具体的にしてください。",
            answer_mode="impact_structured",
        )
        response["caveats"] = ["invalid_structured_answer"]
        response["context_version"] = context_version
        return response

    checked = validate_structured_answer(
        draft,
        fact_pack,
        current_context_version=current_version(),
    )
    cited_facts = _cited_facts(fact_pack, checked.fact_ids)
    response = _base_response(checked.answer, answer_mode="impact_structured")
    response["citations"] = [
        {"id": fact.fact_id, "label": _fact_label(fact)} for fact in cited_facts
    ]
    response["caveats"] = list(
        dict.fromkeys(
            limitation
            for fact in cited_facts
            for limitation in fact.limitations
        )
    )
    response["suggested_questions"] = list(draft.suggested_questions[:3])
    response["context_version"] = context_version
    response["omitted_claim_count"] = len(checked.rejected_claims)
    return response
