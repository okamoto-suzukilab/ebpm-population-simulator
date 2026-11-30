"""Single answer pipeline, initially used only by the Simulation screen."""

from __future__ import annotations

import json
import re
import time
from collections.abc import Callable, Mapping, Sequence
from typing import Any

from app.services.chatbot.answer.conversation import read_conversation_context
from app.services.chatbot.answer.display import format_display_number
from app.services.chatbot.answer.intent import resolve_chat_intent
from app.services.chatbot.answer.models import AnswerTrace, ChatAnswer, ChatTurn, UiContext
from app.services.chatbot.context import AnalysisSnapshot, context_version_for_snapshot
from app.services.chatbot.context import current_context_version
from app.services.data_processor import get_sheet_names
from app.services.chatbot.overview_structured_chat import build_overview_knowledge_response, generate_overview_structured_answer
from app.services.chatbot.planner.overview_question_intent import OVERVIEW_INTENT_RULES, resolve_inherited_metric, resolve_overview_answer_intent, resolve_overview_scope
from app.services.chatbot.planner.execution import execute_operation_plan
from app.services.chatbot.planner.facts import build_capability_fact_pack
from app.services.chatbot.planner.models import Operation, OperationPlan
from app.services.chatbot.planner.simulation_capabilities import build_simulation_capability_handlers
from app.services.chatbot.planner.simulation_change_catalog import (
    build_simulation_change_catalog,
    resolve_change_targets,
)
from app.services.chatbot.planner.simulation_question_intent import resolve_simulation_answer_intent
from app.services.chatbot.screen_reference import expand_query_with_screen
from app.services.chatbot.router import route_intent
from app.services.chatbot.simulation_structured_chat import (
    generate_simulation_structured_answer,
    simulation_context_version,
)
from app.services.chatbot.summary_structured_chat import generate_summary_structured_answer
from app.services.chatbot.workflow_observer import (
    WorkflowObserver,
    answer_workflow_observer_from_environment,
)
from app.services.chatbot.structured_answer import parse_structured_answer, validate_structured_answer
from app.services.data_processor import get_stored_simulation_result
from app.services.llm.client import CompletionResult, chat_completion_with_usage
from app.services.llm.model_policy import DEFAULT_MODEL
from app.services.llm.prompt_registry import PromptContract, register_prompt


UsageCompletion = Callable[..., CompletionResult]
EmbedQuery = Callable[[str], object]
SearchIndex = Callable[[object], list[dict]]
ResultLoader = Callable[[], dict[str, Any] | None]
ContextVersionCallable = Callable[[], str]
SheetNamesLoader = Callable[[], Sequence[str]]


NEXT_CANDIDATES_PROMPT = register_prompt(PromptContract(
    name="chatbot.simulation.next_candidates.v1",
    system_prompt=(
        "提示されたfactsだけを使い、次に比較検討できる入力候補を日本語で説明してください。"
        "JSONだけを返し、各claimへfact_idsを付けてください。候補はモデル上の関連であり、"
        "因果効果、実施可能性、改善を保証しないことを明記してください。"
        "『すべき』『実施すれば改善する』とは書かないでください。"
    ),
    max_tokens=700,
    temperature=0.0,
    response_format={"type": "json_object"},
))


def _trace(
    *,
    intent: str,
    response: Mapping[str, Any],
    capability_names: tuple[str, ...],
    started: float,
    model: str | None = None,
    usage: CompletionResult | None = None,
    fallback_reason: str | None = None,
    planner_strategy: str | None = None,
    subject_ids: tuple[str, ...] = (),
    evidence_roles: tuple[str, ...] = (),
    recorded_fact_ids: tuple[str, ...] = (),
    cross_screen_from: str | None = None,
    referenced_screens: tuple[str, ...] = (),
) -> AnswerTrace:
    caveats = response.get("caveats", ())
    fallback_codes = {
        "invalid_simulation_result", "stale_simulation_result", "execution_target_mismatch",
        "invalid_structured_answer", "omitted_ungrounded_claims",
    }
    fallback = fallback_reason or next(
        (str(code) for code in caveats if str(code) in fallback_codes),
        None,
    ) if isinstance(caveats, Sequence) and not isinstance(caveats, str) else None
    citations = response.get("citations", ())
    fact_ids = tuple(
        str(item["id"])
        for item in citations
        if isinstance(item, Mapping)
        and str(item.get("id", "")).startswith(("simulation:", "capability:", "overview:"))
    ) if isinstance(citations, Sequence) else ()
    return AnswerTrace(
        intent=intent,
        capability_names=capability_names,
        fact_ids=recorded_fact_ids or fact_ids,
        fallback_reason=fallback,
        rejected_claim_count=int(response.get("omitted_claim_count", 0) or 0),
        latency_ms=max(0, round((time.perf_counter() - started) * 1000)),
        model=usage.model if usage is not None else model,
        prompt_tokens=usage.prompt_tokens if usage is not None else None,
        completion_tokens=usage.completion_tokens if usage is not None else None,
        answer_mode=str(response["answer_mode"]),
        planner_strategy=planner_strategy,
        subject_ids=subject_ids,
        evidence_roles=evidence_roles,
        cross_screen_from=cross_screen_from,
        referenced_screens=referenced_screens,
    )


def _chat_answer(response: Mapping[str, Any], trace: AnswerTrace) -> ChatAnswer:
    return ChatAnswer(
        answer=str(response["answer"]),
        answer_mode=str(response["answer_mode"]),
        sources=tuple(str(item) for item in response.get("sources", ())),
        citations=tuple(dict(item) for item in response.get("citations", ()) if isinstance(item, Mapping)),
        caveats=tuple(str(item) for item in response.get("caveats", ())),
        suggested_questions=tuple(str(item) for item in response.get("suggested_questions", ())),
        context_version=response.get("context_version"),
        omitted_claim_count=int(response.get("omitted_claim_count", 0) or 0),
        trace=trace,
    )


def _simple_response(answer_text: str, answer_mode: str) -> dict[str, Any]:
    return {
        "answer": answer_text,
        "sources": [],
        "citations": [],
        "caveats": [],
        "suggested_questions": [],
        "answer_mode": answer_mode,
        "context_version": None,
        "omitted_claim_count": 0,
    }


def _compose_how_to_answer(question: str, text: str) -> str:
    terms = {
        term for term in (
            "要因分解", "変更前", "変更後", "入力", "主成分", "説明変数",
            "予測", "差分", "保存", "操作",
        )
        if term in question
    }
    if any(term in question for term in ("図", "グラフ", "見方", "読み方")):
        terms.update(("図", "グラフ", "軸", "凡例", "緑", "赤"))
    if "要因分解" in question:
        terms.update(("寄与", "各要因"))

    lines = [
        line.strip().lstrip("#*- ").strip()
        for line in text.splitlines()
        if line.strip() and not line.lstrip().startswith("#")
    ]
    normalized_question = re.sub(r"[\s、。！？?・「」『』（）()]", "", question.lower())
    question_fragments = {
        normalized_question[index:index + width]
        for width in range(2, min(6, len(normalized_question) + 1))
        for index in range(len(normalized_question) - width + 1)
    }
    scored = [
        (
            10 * sum(term in line for term in terms)
            + len(question_fragments & {
                normalized_line[position:position + width]
                for width in range(2, min(6, len(normalized_line) + 1))
                for position in range(len(normalized_line) - width + 1)
            }),
            index,
            line,
        )
        for index, line in enumerate(lines)
        for normalized_line in (re.sub(r"[\s、。！？?・「」『』（）()]", "", line.lower()),)
    ]
    best_score = max((item[0] for item in scored), default=0)
    minimum_score = max(2, int(best_score * 0.35))
    matched = sorted(
        (item for item in scored if item[0] >= minimum_score),
        key=lambda item: (-item[0], item[1]),
    )[:4]
    selected = sorted(matched, key=lambda item: item[1])
    if selected:
        return "\n".join(item[2] for item in selected)
    # A question such as「このタブの役割は」shares no wording with the manual.
    # The opening lines of the matched section still describe the screen.
    return "\n".join(lines[:3]) if lines else (
        "該当する操作説明を特定できませんでした。質問する操作名をもう少し具体的にしてください。"
    )


def _section_body(hit: Mapping[str, Any]) -> str:
    """Drop the heading-path line the indexer prepends to every chunk."""

    text = str(hit.get("text") or "").strip()
    section = str(hit.get("section") or "").strip()
    if section and text.startswith(section):
        return text[len(section):].strip()
    return text


def _how_to_response(
    question: str,
    *,
    retrieval_query: str | None = None,
    embed_query: EmbedQuery | None,
    search_index: SearchIndex | None,
) -> dict[str, Any]:
    if embed_query is None or search_index is None:
        return _simple_response(
            "この画面では、変更前後の予測値、変更した入力、予測変化量を確認できます。",
            "manual/how_to",
        )
    hits = search_index(embed_query(retrieval_query or question))
    if not hits:
        return _simple_response("この画面の操作説明は用意されていません。", "manual/how_to")
    first = hits[0]
    answer_text = _compose_how_to_answer(question, _section_body(first))
    response = _simple_response(answer_text, "manual/how_to")
    source = str(first.get("source") or "").strip()
    response["sources"] = [source] if source else []
    return response


def _next_candidates_response(
    *,
    result: Mapping[str, Any],
    snapshot: AnalysisSnapshot,
    region: str,
    target: str,
    api_key: str,
    model: str,
    completion_with_usage: UsageCompletion,
) -> tuple[dict[str, Any], tuple[str, ...], CompletionResult, str | None]:
    plan = OperationPlan(
        screen="simulation",
        region=region,
        operations=(
            Operation(action="select", object="target", values=(target,)),
            Operation(action="recommend_next", object="simulation_next_input"),
        ),
    )
    execution = execute_operation_plan(
        plan,
        build_simulation_capability_handlers(result, snapshot.impact_result),
    )
    capability = execution.capabilities[0]
    context_version = simulation_context_version(context_version_for_snapshot(snapshot), result)
    fact_pack = build_capability_fact_pack(
        execution, context_version=context_version, max_facts=60
    )
    lines = []
    for item in capability.records[:5]:
        coefficient = format_display_number(float(item["coefficient"]), role="ratio", with_sign=True)
        changed = "（今回変更済み）" if item["already_changed"] else ""
        lines.append(f"- {item['feature']}：係数{coefficient} {item['unit']}{changed}")
    answer_text = (
        "モデル上で次に比較検討できる入力候補です。\n" + "\n".join(lines)
        + "\n\n係数は統計モデル上の関連であり、実施すれば効果が出ることや変更可能性を保証しません。"
    )
    prompt_facts = fact_pack.to_dict()
    for fact in prompt_facts["facts"]:
        coefficient = fact["values"].get("coefficient")
        if isinstance(coefficient, (int, float)) and not isinstance(coefficient, bool):
            fact["values"]["coefficient"] = format_display_number(
                float(coefficient), role="ratio", with_sign=True
            )
    completion_result = completion_with_usage(
        api_key=api_key,
        model=model,
        prompt=NEXT_CANDIDATES_PROMPT,
        user_prompt=json.dumps({
            "question": "次に比較検討できる入力候補を説明してください。",
            "facts": prompt_facts,
            "required": [
                "モデル上の比較候補であること",
                "効果と実施可能性を保証しないこと",
                "already_changed=trueは変更済みと示すこと",
            ],
        }, ensure_ascii=False, separators=(",", ":")),
    )
    cited_ids = tuple(fact.fact_id for fact in fact_pack.facts[:5])
    fallback_reason: str | None = None
    rejected_claim_count = 0
    try:
        draft = parse_structured_answer(completion_result.text)
        checked = validate_structured_answer(
            draft, fact_pack, current_context_version=context_version
        )
        candidate_text = checked.answer
        required_language = (
            ("モデル", "比較"),
            ("保証",),
        )
        has_changed_candidate = any(
            fact.values.get("already_changed") is True for fact in fact_pack.facts
        )
        mentions_feasibility = any(
            term in candidate_text for term in ("実施可能", "変更可能", "実施の可否")
        )
        if (
            checked.fallback_answer is not None
            or not candidate_text
            or any(not all(term in candidate_text for term in terms) for terms in required_language)
            or not mentions_feasibility
            or (has_changed_candidate and "変更済み" not in candidate_text)
            or "すべき" in candidate_text
        ):
            raise ValueError("candidate answer contract was not met")
        answer_text = candidate_text
        cited_ids = checked.fact_ids
        rejected_claim_count = len(checked.rejected_claims)
    except (TypeError, ValueError):
        fallback_reason = "invalid_structured_answer"

    response = _simple_response(answer_text, "simulation_structured")
    response["caveats"] = list(capability.limitations)
    if rejected_claim_count:
        response["caveats"].append("omitted_ungrounded_claims")
    response["citations"] = [
        {"id": fact.fact_id, "label": f"{fact.values.get('feature')} / 比較候補"}
        for fact in fact_pack.facts if fact.fact_id in cited_ids
    ]
    response["context_version"] = context_version
    response["omitted_claim_count"] = rejected_claim_count
    return response, (capability.capability_name,), completion_result, fallback_reason


def _answer_unobserved(
    *,
    question: str,
    history: Sequence[ChatTurn],
    ui_context: UiContext,
    analysis_snapshot: AnalysisSnapshot,
    api_key: str,
    model: str = DEFAULT_MODEL,
    completion_with_usage: UsageCompletion = chat_completion_with_usage,
    embed_query: EmbedQuery | None = None,
    search_index: SearchIndex | None = None,
    result_loader: ResultLoader = get_stored_simulation_result,
    current_version: ContextVersionCallable | None = None,
    sheet_names_loader: SheetNamesLoader = get_sheet_names,
    cross_screen_from: str | None = None,
    referenced_screens: tuple[str, ...] = (),
) -> ChatAnswer:
    """Answer one Simulation question and retain scalar execution metadata."""

    screen = ui_context.screen.strip().lower()
    if screen not in {"simulation", "overview", "summary"}:
        raise ValueError("新しい回答pipelineは現在シミュレーション・現状把握・まとめ画面だけに対応しています。")
    if not isinstance(api_key, str) or not api_key.strip():
        raise ValueError("APIキーが無効です。")
    if not isinstance(question, str) or not question.strip():
        raise ValueError("メッセージが空です。")
    if screen == "summary":
        started = time.perf_counter()
        route = route_intent(question, screen)
        diagnostics: dict[str, object] = {}
        usage_records: list[CompletionResult] = []
        if route.intent == "out_of_scope":
            response = _simple_response(
                "その内容は資料に記載がありません。このツールの使い方や分析結果について質問してください。",
                "out_of_scope",
            )
        elif route.intent in {"manual/how_to", "troubleshooting"}:
            response = (
                _simple_response("まとめ画面では各分析の結果と未確認事項を確認できます。", "manual/how_to")
                if embed_query is None or search_index is None else _how_to_response(
                    question, retrieval_query=expand_query_with_screen(question, screen),
                    embed_query=embed_query, search_index=search_index)
            )
        else:
            def tracked_completion(**kwargs: Any) -> str:
                result = completion_with_usage(**kwargs)
                usage_records.append(result)
                return result.text

            response = generate_summary_structured_answer(
                api_key=api_key, question=question, snapshot=analysis_snapshot,
                simulation_result=result_loader(), region=ui_context.region, target=ui_context.target,
                history=tuple({"role": turn.role, "content": turn.content} for turn in history),
                model=model, completion=tracked_completion,
                current_version=current_version or current_context_version,
                diagnostics=diagnostics,
                cross_screen_from=cross_screen_from,
                referenced_screens=referenced_screens,
            )
        usage = None
        if usage_records:
            prompt_counts = [item.prompt_tokens for item in usage_records]
            completion_counts = [item.completion_tokens for item in usage_records]
            usage = CompletionResult(
                text="", model=usage_records[-1].model,
                prompt_tokens=None if any(value is None for value in prompt_counts) else sum(prompt_counts),
                completion_tokens=None if any(value is None for value in completion_counts) else sum(completion_counts),
            )
        trace = _trace(
            intent="clarification" if response["answer_mode"] == "summary_clarification" else route.intent,
            response=response, capability_names=tuple(diagnostics.get("capability_names") or ()),
            recorded_fact_ids=tuple(diagnostics.get("fact_ids") or ()),
            started=started, usage=usage,
            fallback_reason=str(diagnostics["fallback_reason"]) if diagnostics.get("fallback_reason") else None,
            planner_strategy=str(diagnostics["planner_strategy"]) if diagnostics.get("planner_strategy") else None,
            cross_screen_from=cross_screen_from, referenced_screens=referenced_screens,
        )
        return _chat_answer(response, trace)
    if screen == "overview":
        started = time.perf_counter()
        scope = resolve_overview_scope(analysis_snapshot.dataframe, region=ui_context.region, compare_region=ui_context.compare_region)
        conversation = read_conversation_context(history)
        effective_question = question.strip()
        if conversation.previous_subject and any(term in effective_question for term in ("それ", "その")):
            inherited_metric = resolve_inherited_metric(conversation.previous_subject, scope.metric_names)
            if inherited_metric is not None:
                effective_question = f"{inherited_metric}は{effective_question}"
        overview_intent = resolve_overview_answer_intent(effective_question, scope=scope)
        decision = resolve_chat_intent(effective_question, ui_context=ui_context, conversation=conversation,
            screen_intent=overview_intent, rules=OVERVIEW_INTENT_RULES)
        diagnostics: dict[str, object] = {}
        usage_records: list[CompletionResult] = []
        usage: CompletionResult | None = None
        if decision.intent == "out_of_scope":
            response = _simple_response(
                "その内容は資料に記載がありません。このツールの使い方や分析結果について質問してください。",
                "out_of_scope",
            )
        elif decision.intent == "general_knowledge" and decision.knowledge_topic:
            response = build_overview_knowledge_response(decision.knowledge_topic)
        elif decision.intent == "how_to":
            response = _how_to_response(question,
                retrieval_query=expand_query_with_screen(question, ui_context.screen),
                embed_query=embed_query, search_index=search_index,
                fallback_text="現状把握タブでは、選択地域の指標一覧、偏差値レーダー、人口ピラミッド、特徴量の可視化、県外転出状況を確認できます。")
        else:
            def tracked_completion(**kwargs: Any) -> str:
                result = completion_with_usage(**kwargs)
                usage_records.append(result)
                return result.text
            response = generate_overview_structured_answer(api_key=api_key, question=effective_question,
                intent=overview_intent, scope=scope, requested_strategy=decision.intent,
                snapshot=analysis_snapshot, sheet_names=tuple(sheet_names_loader()),
                history=tuple({"role": turn.role, "content": turn.content} for turn in history), model=model,
                completion=tracked_completion, current_version=current_version or current_context_version,
                sheet_names_loader=sheet_names_loader, diagnostics=diagnostics)
            if usage_records:
                token_counts = [record.prompt_tokens for record in usage_records]
                completion_counts = [record.completion_tokens for record in usage_records]
                usage = CompletionResult(
                    text="", model=usage_records[-1].model,
                    prompt_tokens=None if any(value is None for value in token_counts) else sum(token_counts),
                    completion_tokens=None if any(value is None for value in completion_counts) else sum(completion_counts),
                )
        trace = _trace(intent=str(diagnostics.get("answer_strategy") or decision.intent), response=response,
            capability_names=tuple(diagnostics.get("capability_names") or ()), started=started, usage=usage,
            fallback_reason=str(diagnostics["fallback_reason"]) if diagnostics.get("fallback_reason") else None,
            planner_strategy=str(diagnostics["planner_strategy"]) if diagnostics.get("planner_strategy") else None,
            subject_ids=tuple(diagnostics.get("subject_ids") or ()),
            evidence_roles=tuple(diagnostics.get("evidence_roles") or ()))
        return _chat_answer(response, trace)
    started = time.perf_counter()
    result = result_loader()
    conversation = read_conversation_context(history)
    effective_question = question.strip()
    inherited_subject: str | None = None
    if isinstance(result, Mapping) and conversation.previous_subject and "その" in effective_question:
        catalog = build_simulation_change_catalog(result)
        resolution = resolve_change_targets(catalog, conversation.previous_subject)
        if len(resolution.change_ids) == 1 and not resolution.ambiguous_names:
            inherited_subject = conversation.previous_subject
            effective_question = f"{inherited_subject}は{effective_question}"

    screen_intent = None
    if isinstance(result, Mapping):
        region = str(result.get("region") or ui_context.region or "").strip()
        target = str(result.get("target") or ui_context.target or "").strip()
        if region and target:
            screen_intent = resolve_simulation_answer_intent(
                effective_question,
                region=region,
                target=target,
                catalog=build_simulation_change_catalog(result),
            )
    decision = resolve_chat_intent(
        effective_question,
        ui_context=ui_context,
        conversation=conversation,
        screen_intent=screen_intent,
    )
    usage: CompletionResult | None = None
    capabilities: tuple[str, ...] = ()
    diagnostics: dict[str, object] = {}

    if decision.intent == "out_of_scope":
        response = _simple_response(
            "その内容は資料に記載がありません。このツールの使い方や分析結果について質問してください。",
            "out_of_scope",
        )
    elif decision.intent == "comparison":
        response = _simple_response(
            "現在のチャットでは2地域の根拠を同時に検証できないため、地域間比較にはまだ対応していません。",
            "comparison",
        )
    elif decision.intent == "how_to":
        repeated_unknown = (
            conversation.previous_was_clarification
            and (screen_intent is None or screen_intent.strategy == "unresolved")
        )
        response = _how_to_response(
            question,
            retrieval_query=expand_query_with_screen(question, ui_context.screen),
            embed_query=None if repeated_unknown else embed_query,
            search_index=None if repeated_unknown else search_index,
        )
    elif decision.intent == "next_candidates" and isinstance(result, Mapping):
        region = str(result.get("region") or "").strip()
        target = str(result.get("target") or "").strip()
        analysis_version = context_version_for_snapshot(analysis_snapshot)
        if result.get("context_version") != analysis_version:
            response = _simple_response(
                "分析結果が更新されたため、保存済みシミュレーションを再実行してください。",
                "simulation_structured",
            )
            response["caveats"] = ["stale_simulation_result"]
            response["context_version"] = analysis_version
            diagnostics["fallback_reason"] = "stale_simulation_result"
        elif ui_context.region and ui_context.region.strip() != region:
            response = _simple_response(
                "質問の地域が保存済みシミュレーション結果と一致するか確認してください。",
                "simulation_clarification",
            )
        elif ui_context.target and ui_context.target.strip() != target:
            response = _simple_response(
                "質問の目的変数が保存済みシミュレーション結果と一致するか確認してください。",
                "simulation_clarification",
            )
        elif region and target:
            try:
                response, capabilities, usage, fallback_reason = _next_candidates_response(
                    result=result,
                    snapshot=analysis_snapshot,
                    region=region,
                    target=target,
                    api_key=api_key,
                    model=model,
                    completion_with_usage=completion_with_usage,
                )
            except ValueError:
                response = _simple_response(
                    "比較候補を安全に取得できませんでした。試算結果を確認して、もう一度質問してください。",
                    "simulation_clarification",
                )
                response["caveats"] = ["capability_failed"]
                diagnostics["fallback_reason"] = "capability_failed"
            else:
                if fallback_reason is not None:
                    diagnostics["fallback_reason"] = fallback_reason
                current_result = result_loader()
                current_scenario = (
                    simulation_context_version(analysis_version, current_result)
                    if isinstance(current_result, Mapping)
                    else "simulation-result-missing"
                )
                if current_scenario != response["context_version"]:
                    response = _simple_response(
                        "分析結果または試算条件が更新されたため、もう一度質問してください。",
                        "simulation_structured",
                    )
                    response["caveats"] = ["stale_simulation_result"]
                    response["context_version"] = simulation_context_version(analysis_version, result)
                    diagnostics["fallback_reason"] = "stale_simulation_result"
        else:
            response = _simple_response("試算の地域と目的変数を確認してください。", "simulation_clarification")
    else:
        def tracked_completion(**kwargs: Any) -> str:
            nonlocal usage
            usage = completion_with_usage(**kwargs)
            return usage.text

        response = generate_simulation_structured_answer(
            api_key=api_key,
            message=effective_question,
            current_region=ui_context.region,
            current_target=ui_context.target,
            history=tuple({"role": turn.role, "content": turn.content} for turn in history),
            model=model,
            completion=tracked_completion,
            snapshotter=lambda: analysis_snapshot,
            current_version=lambda: context_version_for_snapshot(analysis_snapshot),
            result_loader=result_loader,
            diagnostics=diagnostics,
        )
        recorded_capabilities = diagnostics.get("capability_names")
        if isinstance(recorded_capabilities, tuple):
            capabilities = tuple(str(name) for name in recorded_capabilities)
        elif screen_intent is not None and response.get("answer_mode") == "simulation_structured":
            roles = set(screen_intent.requested_roles)
            capabilities = tuple(name for name, selected in (
                ("get_simulation_before_after", bool(roles & {"before_predicted", "before_actual", "after"})),
                ("get_simulation_changed_inputs", "changed_inputs" in roles),
                ("get_simulation_prediction_delta", "total_delta" in roles),
            ) if selected)
        response_subject = inherited_subject
        if (
            response_subject is None
            and isinstance(result, Mapping)
            and screen_intent is not None
            and len(screen_intent.change_ids) == 1
        ):
            names = build_simulation_change_catalog(result).canonical_names(screen_intent.change_ids)
            response_subject = names[0] if names else None
        if response_subject and not str(response["answer"]).startswith("〈"):
            response["answer"] = f"〈{response_subject}〉について、{response['answer']}"

    final_intent = (
        "clarification"
        if response.get("answer_mode") == "simulation_clarification"
        else str(diagnostics.get("answer_strategy") or decision.intent)
    )
    trace = _trace(
        intent=final_intent,
        response=response,
        capability_names=capabilities,
        started=started,
        model=model if usage is not None else None,
        usage=usage,
        fallback_reason=(
            str(diagnostics["fallback_reason"])
            if diagnostics.get("fallback_reason") is not None
            else None
        ),
    )
    return _chat_answer(response, trace)


def answer(
    *,
    question: str,
    history: Sequence[ChatTurn],
    ui_context: UiContext,
    analysis_snapshot: AnalysisSnapshot,
    api_key: str,
    model: str = DEFAULT_MODEL,
    completion_with_usage: UsageCompletion = chat_completion_with_usage,
    embed_query: EmbedQuery | None = None,
    search_index: SearchIndex | None = None,
    result_loader: ResultLoader = get_stored_simulation_result,
    observer: WorkflowObserver | None = None,
    current_version: ContextVersionCallable | None = None,
    sheet_names_loader: SheetNamesLoader = get_sheet_names,
    cross_screen_from: str | None = None,
    referenced_screens: tuple[str, ...] = (),
) -> ChatAnswer:
    """Answer one Simulation question within the configured observation span."""

    active_observer = observer or answer_workflow_observer_from_environment()
    trace_attributes: dict[str, object] = {}
    completed_answer: ChatAnswer | None = None
    operation_error: BaseException | None = None

    def run_answer() -> ChatAnswer:
        nonlocal completed_answer, operation_error
        try:
            completed_answer = _answer_unobserved(
                question=question,
                history=history,
                ui_context=ui_context,
                analysis_snapshot=analysis_snapshot,
                api_key=api_key,
                model=model,
                completion_with_usage=completion_with_usage,
                embed_query=embed_query,
                search_index=search_index,
                result_loader=result_loader,
                current_version=current_version,
                sheet_names_loader=sheet_names_loader,
                cross_screen_from=cross_screen_from,
                referenced_screens=referenced_screens,
            )
        except BaseException as exc:
            operation_error = exc
            raise
        trace = completed_answer.trace
        trace_attributes.update({
            "intent": trace.intent,
            "capability_names": trace.capability_names,
            "fact_ids": trace.fact_ids,
            "fallback_reason": trace.fallback_reason,
            "rejected_claim_count": trace.rejected_claim_count,
            "latency_ms": trace.latency_ms,
            "model": trace.model,
            "prompt_tokens": trace.prompt_tokens,
            "completion_tokens": trace.completion_tokens,
            "answer_mode": trace.answer_mode,
            "planner_strategy": trace.planner_strategy,
            "subject_ids": trace.subject_ids,
            "evidence_roles": trace.evidence_roles,
            "cross_screen_from": trace.cross_screen_from,
            "referenced_screens": trace.referenced_screens,
        })
        return completed_answer

    try:
        return active_observer.observe(
            "chatbot_answer",
            span_type="WORKFLOW",
            inputs={"question": question, "history": history, "ui_context": ui_context},
            attributes=trace_attributes,
            operation=run_answer,
        )
    except Exception:
        if operation_error is not None:
            raise
        if completed_answer is not None:
            return completed_answer
        return run_answer()
