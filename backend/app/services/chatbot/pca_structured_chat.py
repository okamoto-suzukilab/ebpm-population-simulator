"""End-to-end structured question answering for the PCA screen."""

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
from app.services.chatbot.planner.pca_capabilities import build_pca_capability_handlers
from app.services.chatbot.planner.pca_knowledge import (
    classify_pca_knowledge_question,
    resolve_pca_knowledge,
)
from app.services.chatbot.planner.question_planner import (
    QuestionPlanningResult,
    plan_pca_question,
)
from app.services.chatbot.structured_answer import (
    StructuredAnswerDraft,
    parse_structured_answer,
    validate_structured_answer,
)
from app.services.llm.client import chat_completion
from app.services.llm.model_policy import DEFAULT_MODEL
from app.services.llm.prompt_registry import PromptContract, register_prompt


MAX_ANSWER_FACTS = 60

PCA_ANSWER_PROMPT = register_prompt(
    PromptContract(
        name="chatbot.pca.structured_answer.v2",
        system_prompt=(
            "あなたは主成分分析画面の結果を説明します。回答は指定されたJSONだけを返してください。"
            f"{USER_FACING_NAME_INSTRUCTION}"
            "各claims要素は独立した短い日本語文と、その文を直接裏付けるfact_idsを必ず持ちます。"
            "提示されていないfact ID、数値、地域、特徴量、因果関係を作らないでください。"
            "limitationsを守り、PCAが因果関係を示すとは断定しないでください。"
            "質問への直接の答えを最初に置き、その後に理由と確認ポイントを続けてください。"
            "同じ内容を言い換えて繰り返さず、質問に不要なfactsを網羅的に列挙しないでください。"
            "一般知識のfactsは現在データの個別結果として断定せず、現在結果のfactsとは明確に区別してください。"
            "ラベルは数学的に一意な正解ではなく、混合比率から作る要約名として扱ってください。"
            "符号、寄与率、得点、偏差値を良し悪しの評価へ短絡させないでください。"
            "caveatsはfactsのlimitationsにある注意だけを使ってください。"
            "質問へ必要十分な2〜5件程度のclaimを返し、suggested_questionsは現在の質問を深掘りするものを最大3件にしてください。"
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
_PCA_CLARIFICATION_QUESTION = "PCA結果のどの内容を確認しますか？"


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


def _clarification_response(
    execution: OperationPlanExecution,
    *,
    context_version: str,
) -> dict[str, Any]:
    response = _base_response(
        "PCA結果のどの内容を確認しますか？",
        answer_mode="pca_clarification",
    )
    for capability in execution.capabilities:
        if capability.capability_name != "request_pca_clarification":
            continue
        if not capability.records:
            break
        record = capability.records[0]
        question = record.get("question")
        candidates = record.get("candidates")
        if isinstance(question, str) and question.strip():
            response["answer"] = question.strip()
        if isinstance(candidates, Sequence) and not isinstance(candidates, (str, bytes)):
            response["suggested_questions"] = [
                item.strip()
                for item in candidates
                if isinstance(item, str) and item.strip()
            ][:5]
        break
    response["context_version"] = context_version
    return response


def _follows_pca_clarification(history: Sequence[Mapping[str, object]]) -> bool:
    for turn in reversed(history):
        if turn.get("role") != "assistant":
            continue
        content = turn.get("content")
        return isinstance(content, str) and _PCA_CLARIFICATION_QUESTION in content
    return False


def _fallback_knowledge_aspect(message: str) -> str:
    normalised = message.casefold()
    if any(word in normalised for word in ("ラベル", "名前", "命名")):
        return "labeling_guidance"
    if any(word in normalised for word in ("重複", "ダブ", "同じ変数", "同じ元変数")):
        return "variable_overlap"
    if any(word in normalised for word in ("符号", "プラス", "マイナス", "正負")):
        return "sign_indeterminacy"
    return "general_interpretation"


def _general_interpretation_response(
    message: str,
    *,
    context_version: str | None,
    aspect: str | None = None,
) -> dict[str, Any]:
    aspect = aspect or _fallback_knowledge_aspect(message)
    entry = resolve_pca_knowledge((aspect,))
    checkpoints = "\n".join(f"- {item}" for item in entry.checkpoints)
    response = _base_response(
        f"{entry.explanation}\n\n確認ポイント：\n{checkpoints}",
        answer_mode="pca_general_guidance",
    )
    response["citations"] = [
        {
            "id": f"pca-method:knowledge:{aspect}",
            "label": f"PCAの一般知識 / {entry.topic}",
        }
    ]
    response["caveats"] = ["これは一般的なPCAの読み方であり、現在のデータの個別結果を断定するものではありません。"]
    response["suggested_questions"] = [
        "PC1とPC2の寄与率とラベルを比較して",
        "PC1の混合比率上位5項目を教えて",
    ]
    response["context_version"] = context_version
    return response


def _safe_execution_error(exc: PlanExecutionError, *, context_version: str) -> dict[str, Any]:
    cause = exc.__cause__
    message = str(cause) if isinstance(cause, ValueError) else ""
    if "component exceeds selected_count" in message:
        answer = "選択されている主成分数を超える主成分には回答できません。主成分分析画面で選択中の範囲を確認してください。"
    elif "見つかりません" in message:
        answer = "選択した地域が現在の主成分分析結果に見つかりません。主成分分析画面の地域を選び直してください。"
    else:
        answer = "現在のPCA結果から回答材料を準備できませんでした。対象の主成分や地域を確認してください。"
    response = _base_response(answer, answer_mode="pca_clarification")
    response["suggested_questions"] = [
        "選択中の主成分数を教えて",
        "PC1の寄与率を教えて",
        "この画面を説明して",
    ]
    response["caveats"] = [exc.code]
    response["context_version"] = context_version
    return response


def _answer_request(
    question: str,
    planning: QuestionPlanningResult,
    fact_pack: CapabilityFactPack,
) -> str:
    payload = {
        "question": question,
        "operation_plan": planning.plan.model_dump(mode="json"),
        "facts": fact_pack.to_dict(),
        "response_schema": StructuredAnswerDraft.model_json_schema(),
        "required_response": {
            "context_version": fact_pack.context_version,
            "claims": [
                {"text": "factだけで裏付けられる短い文", "fact_ids": ["提示済みID"]}
            ],
            "caveats": ["factsのlimitationsにある注意"],
            "suggested_questions": ["このfactsから続けて確認できる質問"],
        },
    }
    return json.dumps(payload, ensure_ascii=False, separators=(",", ":"))


def _fact_label(fact: CapabilityFact) -> str:
    values = fact.values
    capability = fact.capability_name
    if capability == "get_pca_top_features":
        component = fact.arguments.get("component")
        feature = values.get("feature")
        return f"PC{component} / {feature} / 混合比率"
    if capability == "get_pca_component_details":
        return f"PC{values.get('component')} / 寄与率・ラベル"
    if capability == "get_pca_region_scores":
        return f"{values.get('region')} / PC{values.get('component')} / 偏差値"
    if capability == "get_pca_component_count_guidance":
        return "主成分数 / 累積寄与率の目安"
    if capability == "get_pca_next_step_guidance":
        return "主成分分析 / 次の分析候補"
    if capability == "get_pca_screen_summary":
        return "主成分分析 / 分析条件"
    if capability == "get_pca_interpretation_guidance":
        topic = values.get("topic")
        return f"PCAの一般知識 / {topic}" if isinstance(topic, str) else "PCAの一般知識"
    return format_fact_citation_label(fact.fact_id)


def _cited_facts(
    fact_pack: CapabilityFactPack,
    fact_ids: Sequence[str],
) -> tuple[CapabilityFact, ...]:
    by_id = {fact.fact_id: fact for fact in fact_pack.facts}
    return tuple(by_id[fact_id] for fact_id in fact_ids if fact_id in by_id)


def _unique_text(values: Sequence[str]) -> list[str]:
    return list(dict.fromkeys(value for value in values if value))


def generate_pca_structured_answer(
    *,
    api_key: str,
    message: str,
    current_region: str | None = None,
    history: Sequence[Mapping[str, object]] = (),
    model: str = DEFAULT_MODEL,
    planner: PlanningCallable = plan_pca_question,
    planner_completion: CompletionCallable = chat_completion,
    completion: CompletionCallable = chat_completion,
    snapshotter: SnapshotCallable = snapshot_analysis_state,
    current_version: ContextVersionCallable = current_context_version,
) -> dict[str, Any]:
    """Plan, execute, ground, and assemble one PCA answer.

    Provider failures deliberately propagate to the API layer. Invalid model
    JSON or unsupported claims are converted into bounded, user-safe answers.
    """

    if not isinstance(api_key, str) or not api_key.strip():
        raise ValueError("APIキーが無効です。")
    if not isinstance(message, str) or not message.strip():
        raise ValueError("メッセージが空です。")

    normalised_message = message.strip()
    knowledge_aspect = classify_pca_knowledge_question(normalised_message)
    if knowledge_aspect is not None:
        return _general_interpretation_response(
            normalised_message,
            context_version=None,
            aspect=knowledge_aspect,
        )

    snapshot = snapshotter()
    if snapshot.pca_result is None:
        return _base_response(
            "PCA分析が未実行のため回答できません。先にPCAを実行してください。",
            answer_mode="pca_structured",
        )
    context_version = context_version_for_snapshot(snapshot)

    planning = planner(
        api_key=api_key,
        question=normalised_message,
        current_region=current_region,
        available_components=tuple(
            range(1, len(snapshot.pca_result.get("components") or ()) + 1)
        ),
        history=history,
        model=model,
        completion=planner_completion,
    )
    try:
        handlers = build_pca_capability_handlers(
            snapshot.pca_result,
            selected_count=snapshot.pca_components_count,
            labels=snapshot.pca_labels,
        )
        execution = execute_operation_plan(planning.plan, handlers)
    except PlanExecutionError as exc:
        return _safe_execution_error(exc, context_version=context_version)
    except ValueError:
        response = _base_response(
            "現在のPCA結果を読み取れませんでした。PCAを再実行してから、もう一度質問してください。",
            answer_mode="pca_structured",
        )
        response["caveats"] = ["invalid_pca_result"]
        response["context_version"] = context_version
        return response

    if not planning.ready and _follows_pca_clarification(history):
        return _general_interpretation_response(
            normalised_message,
            context_version=context_version,
        )

    if not planning.ready:
        return _clarification_response(execution, context_version=context_version)

    if tuple(item.capability_name for item in execution.capabilities) != planning.capability_names:
        response = _base_response(
            "質問の実行計画を安全に確認できなかったため、回答を控えました。もう一度質問してください。",
            answer_mode="pca_structured",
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
            "回答に必要なPCA根拠が上限または形式の条件を満たしませんでした。質問範囲を絞ってください。",
            answer_mode="pca_structured",
        )
        response["caveats"] = [exc.code]
        response["context_version"] = context_version
        return response

    if not fact_pack.facts:
        response = _base_response(
            "質問に対応するPCA結果がありませんでした。対象を具体的にして、もう一度質問してください。",
            answer_mode="pca_clarification",
        )
        response["context_version"] = context_version
        return response

    raw_answer = completion(
        api_key=api_key,
        model=model,
        prompt=PCA_ANSWER_PROMPT,
        user_prompt=_answer_request(normalised_message, planning, fact_pack),
    )
    try:
        draft = parse_structured_answer(raw_answer)
    except (TypeError, ValueError, ValidationError):
        response = _base_response(
            "回答の形式を安全に確認できませんでした。対象を具体的にして、もう一度質問してください。",
            answer_mode="pca_structured",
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
    response = _base_response(checked.answer, answer_mode="pca_structured")
    response["citations"] = [
        {"id": fact.fact_id, "label": _fact_label(fact)} for fact in cited_facts
    ]
    response["caveats"] = _unique_text(
        [limitation for fact in cited_facts for limitation in fact.limitations]
    )
    response["suggested_questions"] = list(draft.suggested_questions[:3])
    response["context_version"] = context_version
    response["omitted_claim_count"] = len(checked.rejected_claims)
    return response
