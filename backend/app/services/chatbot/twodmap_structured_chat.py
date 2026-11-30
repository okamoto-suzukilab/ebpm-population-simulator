"""End-to-end structured question answering for the TwoDMap screen."""

from __future__ import annotations

import json
import re
from collections.abc import Callable, Mapping, Sequence
from typing import Any

from pydantic import ValidationError

from app.services.analysis.pca import find_region_column
from app.services.analysis.twodmap import TWODMAP_TARGETS, build_twodmap_dataset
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
from app.services.chatbot.planner.question_planner import QuestionPlanningResult
from app.services.chatbot.planner.twodmap_capabilities import build_twodmap_capability_handlers
from app.services.chatbot.planner.twodmap_knowledge import (
    classify_twodmap_knowledge_question,
    resolve_twodmap_knowledge,
)
from app.services.chatbot.planner.twodmap_question_planner import plan_twodmap_question
from app.services.chatbot.structured_answer import (
    StructuredAnswerDraft,
    parse_structured_answer,
    validate_structured_answer,
)
from app.services.llm.client import chat_completion
from app.services.llm.model_policy import DEFAULT_MODEL
from app.services.llm.prompt_registry import PromptContract, register_prompt


MAX_ANSWER_FACTS = 60
_REGION_SCOPE_RE = re.compile(
    r"(?:^|[\s　「『（(、,:：])"
    r"([一-龥ぁ-んァ-ヶー]{1,12}(?:都|道|府|県|市|区|町|村))"
    r"(?=$|[\s　のはがをでもとへに、。,.」』）)])"
)

TWODMAP_ANSWER_PROMPT = register_prompt(
    PromptContract(
        name="chatbot.twodmap.structured_answer.v1",
        system_prompt=(
            "あなたは4象限分析画面の結果を説明します。指定されたJSONだけを返してください。"
            f"{USER_FACING_NAME_INSTRUCTION}"
            "各claimは、その文を直接裏付けるfact_idsを持つ短い日本語文にしてください。"
            "提示されていない地域、目的変数、説明変数、座標、象限を作らないでください。"
            "xは横軸の標準化値、yは縦軸の重回帰分析係数由来の寄与度です。"
            "軸を説明するclaimでは、x_axisを必ず「横軸」、y_axisを必ず「縦軸」と書き、"
            "「x軸」「y軸」という表記へ置き換えないでください。"
            "座標値を述べる場合は対応するx_unitまたはy_unitを一字一句そのまま含めてください。"
            "質問で座標値を明示的に求められていない場合は、座標値を述べないでください。"
            "象限内の説明変数を問われた場合は、factのfeatureとquadrantを同じclaimに明記してください。"
            "寄与度を地域固有の寄与量、因果効果、施策効果として断定しないでください。"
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
    entry = resolve_twodmap_knowledge(topic)
    checkpoints = "\n".join(f"- {item}" for item in entry.checkpoints)
    response = _base_response(
        f"{entry.explanation}\n\n確認ポイント：\n{checkpoints}",
        answer_mode="twodmap_general_guidance",
    )
    response["citations"] = [{
        "id": f"twodmap-method:knowledge:{topic}",
        "label": f"4象限分析の一般知識 / {entry.topic}",
    }]
    response["caveats"] = [
        "一般的な4象限分析の説明であり、現在の分析結果を個別に断定するものではありません。"
    ]
    response["suggested_questions"] = [
        "横軸と縦軸の意味は？",
        "右上にはどの説明変数がありますか？",
        "4象限から因果関係を判断できますか？",
    ]
    return response


def _question_has_analysis_scope(message: str, current_region: str | None) -> bool:
    selected = str(current_region or "").strip()
    return bool(
        (selected and selected in message)
        or any(target in message for target in TWODMAP_TARGETS)
        or _REGION_SCOPE_RE.search(message)
        or any(term in message for term in ("この結果", "現在の結果", "選択中"))
    )


def _available_regions(snapshot: AnalysisSnapshot) -> tuple[str, ...]:
    dataframe = snapshot.cause_dataframe
    if dataframe is None:
        return ()
    region_column = find_region_column(dataframe)
    return tuple(dict.fromkeys(
        value
        for raw in dataframe[region_column]
        for value in (str(raw).strip(),)
        if value
    ))


def _resolve_region(
    message: str,
    current_region: str | None,
    available_regions: Sequence[str],
) -> str | None:
    selected = str(current_region or "").strip()
    mentioned = tuple(region for region in available_regions if region in message)
    if selected:
        if mentioned and mentioned != (selected,):
            return None
        return selected
    return mentioned[0] if len(mentioned) == 1 else None


def _resolve_target(message: str, current_target: str | None) -> str | None:
    mentioned = tuple(target for target in TWODMAP_TARGETS if target in message)
    selected = str(current_target or "").strip()
    if selected:
        if selected not in TWODMAP_TARGETS or (mentioned and mentioned != (selected,)):
            return None
        return selected
    return mentioned[0] if len(mentioned) == 1 else None


def _clarification_response(
    *, context_version: str | None, region: str | None, target: str | None, features: Sequence[str] = ()
) -> dict[str, Any]:
    if region is None:
        answer = "4象限分析で確認する地域を選択してください。"
    elif target is None:
        answer = "4象限分析で確認する目的変数を選択してください。"
    else:
        answer = f"{region}の{target}について、軸・象限・説明変数のどれを確認しますか？"
    response = _base_response(answer, answer_mode="twodmap_clarification")
    if region and target:
        response["suggested_questions"] = [
            "横軸と縦軸の意味を教えて",
            "右上にある説明変数を教えて",
        ]
        if features:
            response["suggested_questions"].append(f"{features[0]}はどの象限ですか？")
    response["context_version"] = context_version
    return response


def _answer_request(
    question: str, planning: QuestionPlanningResult, fact_pack: CapabilityFactPack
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
    if fact.capability_name == "get_twodmap_axis_summary":
        return f"{values.get('region')} / {values.get('target')} / 4象限の軸"
    if fact.capability_name == "get_twodmap_quadrant_points":
        return f"{values.get('region')} / {values.get('feature')} / {values.get('quadrant')}"
    if fact.capability_name == "get_twodmap_feature_position":
        return f"{values.get('region')} / {values.get('feature')} / 座標と象限"
    return format_fact_citation_label(fact.fact_id)


def _cited_facts(fact_pack: CapabilityFactPack, fact_ids: Sequence[str]) -> tuple[CapabilityFact, ...]:
    by_id = {fact.fact_id: fact for fact in fact_pack.facts}
    return tuple(by_id[fact_id] for fact_id in fact_ids if fact_id in by_id)


def generate_twodmap_structured_answer(
    *,
    api_key: str,
    message: str,
    current_region: str | None = None,
    current_target: str | None = None,
    history: Sequence[Mapping[str, object]] = (),
    model: str = DEFAULT_MODEL,
    planner: PlanningCallable = plan_twodmap_question,
    planner_completion: CompletionCallable = chat_completion,
    completion: CompletionCallable = chat_completion,
    snapshotter: SnapshotCallable = snapshot_analysis_state,
    current_version: ContextVersionCallable = current_context_version,
) -> dict[str, Any]:
    """Plan, execute, ground, and assemble one TwoDMap answer."""

    if not isinstance(api_key, str) or not api_key.strip():
        raise ValueError("APIキーが無効です。")
    if not isinstance(message, str) or not message.strip():
        raise ValueError("メッセージが空です。")
    question = message.strip()
    knowledge_topic = classify_twodmap_knowledge_question(question)
    if knowledge_topic is not None and not _question_has_analysis_scope(
        question, current_region
    ):
        return _general_knowledge_response(knowledge_topic)

    snapshot = snapshotter()
    context_version = context_version_for_snapshot(snapshot)
    if snapshot.pca_result is None or snapshot.impact_result is None or snapshot.cause_dataframe is None:
        if knowledge_topic is not None:
            return _general_knowledge_response(knowledge_topic)
        response = _base_response(
            "4象限分析の前提が未実行です。先にPCAとImpact分析を実行し、説明変数データを確認してください。",
            answer_mode="twodmap_structured",
        )
        response["context_version"] = context_version
        return response

    region = _resolve_region(question, current_region, _available_regions(snapshot))
    target = _resolve_target(question, current_target)
    if region is None or target is None:
        return _clarification_response(
            context_version=context_version, region=region, target=target
        )
    try:
        dataset = build_twodmap_dataset(
            snapshot.impact_result,
            snapshot.cause_dataframe,
            region,
            snapshot.pca_result,
            target,
        )
        features = tuple(
            str(point.get("name") or "").strip()
            for point in dataset.get("points", ())
            if isinstance(point, Mapping) and str(point.get("name") or "").strip()
        )
        planning = planner(
            api_key=api_key,
            question=question,
            current_region=region,
            current_target=target,
            available_features=features,
            history=history,
            model=model,
            completion=planner_completion,
        )
        execution = execute_operation_plan(
            planning.plan,
            build_twodmap_capability_handlers(dataset),
        )
    except PlanExecutionError as exc:
        response = _clarification_response(
            context_version=context_version, region=region, target=target
        )
        response["caveats"] = [exc.code]
        return response
    except ValueError as exc:
        response = _clarification_response(
            context_version=context_version, region=region, target=target
        )
        response["caveats"] = [str(exc)]
        return response

    if not planning.ready:
        return _clarification_response(
            context_version=context_version, region=region, target=target, features=features
        )
    if tuple(item.capability_name for item in execution.capabilities) != planning.capability_names:
        response = _base_response(
            "質問の実行計画を安全に確認できなかったため、回答を控えました。もう一度質問してください。",
            answer_mode="twodmap_structured",
        )
        response["caveats"] = ["execution_target_mismatch"]
        response["context_version"] = context_version
        return response
    try:
        fact_pack = build_capability_fact_pack(
            execution, context_version=context_version, max_facts=MAX_ANSWER_FACTS
        )
    except FactBuildError as exc:
        response = _base_response(
            "回答に必要な4象限分析の根拠が上限または形式の条件を満たしませんでした。質問範囲を絞ってください。",
            answer_mode="twodmap_structured",
        )
        response["caveats"] = [exc.code]
        response["context_version"] = context_version
        return response
    if not fact_pack.facts:
        response = _base_response(
            "指定した条件に該当する説明変数はありませんでした。別の象限を指定してください。",
            answer_mode="twodmap_structured",
        )
        response["context_version"] = context_version
        return response

    raw_answer = completion(
        api_key=api_key,
        model=model,
        prompt=TWODMAP_ANSWER_PROMPT,
        user_prompt=_answer_request(question, planning, fact_pack),
    )
    try:
        draft = parse_structured_answer(raw_answer)
    except (TypeError, ValueError, ValidationError):
        response = _base_response(
            "回答の形式を安全に確認できませんでした。対象を具体的にしてください。",
            answer_mode="twodmap_structured",
        )
        response["caveats"] = ["invalid_structured_answer"]
        response["context_version"] = context_version
        return response

    checked = validate_structured_answer(
        draft, fact_pack, current_context_version=current_version()
    )
    cited_facts = _cited_facts(fact_pack, checked.fact_ids)
    response = _base_response(checked.answer, answer_mode="twodmap_structured")
    response["citations"] = [
        {"id": fact.fact_id, "label": _fact_label(fact)} for fact in cited_facts
    ]
    response["caveats"] = list(dict.fromkeys(
        limitation for fact in cited_facts for limitation in fact.limitations
    ))
    response["suggested_questions"] = list(draft.suggested_questions[:3])
    response["context_version"] = context_version
    response["omitted_claim_count"] = len(checked.rejected_claims)
    return response
