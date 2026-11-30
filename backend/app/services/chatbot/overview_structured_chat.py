"""Structured, read-only answers for the current-state analysis screen."""

from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any, Callable

from app.services.chatbot.answer.display import format_display_number
from app.services.chatbot.context import AnalysisSnapshot, context_version_for_snapshot
from app.services.chatbot.planner.execution import (
    OperationPlanExecution,
    PlanExecutionError,
    execute_operation_plan,
)
from app.services.chatbot.planner.facts import FactBuildError, build_capability_fact_pack
from app.services.chatbot.planner.overview_capabilities import build_overview_capability_handlers
from app.services.chatbot.planner.overview_knowledge import resolve_overview_knowledge
from app.services.chatbot.planner.overview_question_intent import OverviewAnswerIntent, OverviewScope
from app.services.chatbot.planner.overview_question_planner import extract_metric_names, plan_overview_question
from app.services.chatbot.structured_answer import (
    STALE_CONTEXT_FALLBACK,
    StructuredAnswerDraft,
    parse_structured_answer,
    validate_structured_answer,
)
from app.services.chatbot.labels import USER_FACING_NAME_INSTRUCTION
from app.services.llm.prompt_registry import PromptContract, register_prompt

OVERVIEW_ANSWER_PROMPT = register_prompt(PromptContract(
    name="chatbot.overview.structured_answer.v1",
    system_prompt=(
        "現状把握タブの記述統計を、提示されたfactsだけから説明してください。"
        f"{USER_FACING_NAME_INSTRUCTION}"
        "JSONだけを返し、各claimには直接裏付けるfact_idsを付けてください。"
        "数値・単位はfactsの表示値だけを使い、原因や施策効果を断定しないでください。"
        "地域名は選択地域と比較地域だけを使ってください。"
    ),
    max_tokens=900,
    temperature=0.0,
    response_format={"type": "json_object"},
))
MAX_ANSWER_FACTS = 60


@dataclass(frozen=True, slots=True)
class OverviewFactAnswer:
    answer_text: str
    fact_ids: tuple[str, ...]
    suggested_questions: tuple[str, ...]


def build_overview_context_version(analysis_context_version: str, sheet_names: Sequence[str]) -> str:
    payload = json.dumps(sorted(str(name) for name in sheet_names), ensure_ascii=False)
    digest = hashlib.sha256(f"{analysis_context_version}\n{payload}".encode("utf-8")).hexdigest()[:16]
    return f"overview-{digest}"


def format_rate_percent(value: float, *, with_sign: bool = False) -> str:
    rendered = format_display_number(value * 100, role="rate_percent", with_sign=with_sign)
    return f"{rendered.removesuffix('未満')}%未満" if rendered.endswith("未満") else f"{rendered}%"


def _response(answer: str, mode: str, *, context_version: str | None = None,
              caveats: Sequence[str] = (), citations: Sequence[Mapping[str, str]] = (),
              suggested: Sequence[str] = ()) -> dict[str, Any]:
    return {"answer": answer, "sources": [], "citations": list(citations), "caveats": list(caveats),
            "suggested_questions": list(suggested), "answer_mode": mode,
            "context_version": context_version, "omitted_claim_count": 0}


def build_overview_knowledge_response(topic: str) -> dict[str, Any]:
    entry = resolve_overview_knowledge(topic)
    answer = f"{entry.explanation}\n\n確認ポイント：\n" + "\n".join(f"- {item}" for item in entry.checkpoints)
    return _response(answer, "general_knowledge", caveats=("一般的な用語の説明であり、現在のデータの個別結果を示すものではありません。",))


def build_overview_clarification_response(code: str, *, scope: OverviewScope,
                                           context_version: str | None = None,
                                           mentioned_names: Sequence[str] = ()) -> dict[str, Any]:
    labels = {
        "missing_data": "データ読み込みタブでファイルをアップロードしてください。",
        "missing_region": "現状把握タブで地域を選択してください。",
        "missing_rate_metrics": "人口関係データから率の指標を算出できませんでした。『人口』列などを確認してください。",
        "missing_compare_region": "比較地域を選択してください。現状把握タブ上部の比較地域セレクタで地域を選ぶと、その地域との差を回答できます。",
        "non_finite_value": "有効な数値が得られませんでした。データの該当列を確認してください。",
        "region_mismatch": f"質問にある{'、'.join(mentioned_names)}は、現在選択している地域（{scope.region or '未選択'}）と異なります。現状把握タブで地域を選択し直してください。",
        "compare_region_mismatch": f"質問にある{'、'.join(mentioned_names)}は、現在の比較地域（{scope.compare_region or '未選択'}）と異なります。比較地域を選択し直してください。",
    }
    answer = labels.get(code)
    if answer is None and code == "unknown_metric":
        answer = f"{', '.join(mentioned_names)}は現在のデータでは算出されていません。確認できる指標は{'、'.join(scope.metric_names)}です。どの指標について確認しますか？"
    if answer is None:
        answer = f"{scope.region or '選択地域'}について、どの指標（{'、'.join(scope.metric_names)}）の値・偏差値・順位などを確認しますか？"
    return _response(answer, "overview_clarification", context_version=context_version, caveats=(code,))


def _format_position(record: Mapping[str, object]) -> str:
    bits: list[str] = []
    mean = record.get("mean_value_ratio")
    diff = record.get("diff_from_mean_ratio")
    deviation = record.get("deviation_score")
    rank = record.get("rank")
    count = record.get("region_count")
    if isinstance(mean, (int, float)): bits.append(f"全地域平均{format_rate_percent(float(mean))}")
    if isinstance(diff, (int, float)): bits.append(f"平均との差{format_rate_percent(float(diff), with_sign=True)}")
    if isinstance(deviation, (int, float)): bits.append(f"偏差値{format_display_number(float(deviation), role='deviation_score')}")
    if isinstance(rank, int) and isinstance(count, int): bits.append(f"{count}地域中{rank}位")
    return "、".join(bits)


def compose_overview_fact_answer(fact_pack: Any, *, scope: OverviewScope,
                                 is_reason_question: bool) -> OverviewFactAnswer:
    """Compose a deterministic answer for fact roles that need no generated prose."""
    lines: list[str] = []
    for fact in fact_pack.facts:
        values = fact.values
        if fact.capability_name == "get_overview_region_metric":
            metric = str(values.get("metric", "指標"))
            position = _format_position(values)
            line = f"{scope.region}の{metric}は{format_rate_percent(float(values['selected_value_ratio']))}です"
            lines.append(line + (f"（{position}）" if position else "") + "。")
        elif fact.capability_name == "get_overview_metric_summary":
            metric = str(values.get("metric", "指標"))
            position = _format_position(values)
            lines.append(f"- {metric}：{format_rate_percent(float(values['selected_value_ratio']))}（{position}）")
        elif fact.capability_name == "get_overview_compare_diff":
            metric = str(values.get("metric", "指標"))
            difference = values.get("diff_vs_compare_ratio")
            diff_text = format_rate_percent(float(difference), with_sign=True) if isinstance(difference, (int, float)) else "算出不可"
            lines.append(
                f"- {metric}：{scope.region}{format_rate_percent(float(values['selected_value_ratio']))}、"
                f"{scope.compare_region}{format_rate_percent(float(values['compare_value_ratio']))}、差{diff_text}"
            )
        elif fact.capability_name == "get_overview_available_analyses":
            panel = str(values.get("panel", "分析"))
            if values.get("available"):
                lines.append(f"- {panel}：{values['screen_location']}で確認できます")
            else:
                lines.append(f"- {panel}：必要なシート（{values['required_sheet']}）が無いため表示されません")
        elif fact.capability_name == "get_overview_next_analysis":
            line = f"次は{values['next_screen']}タブを確認できます（{values['prerequisite_state']}）。"
            if values.get("reason_metric") and values.get("reason_deviation_score") is not None:
                line += f"{scope.region}では{values['reason_metric']}の偏差値が{format_display_number(float(values['reason_deviation_score']), role='deviation_score')}で、全地域平均から最も離れています。"
            lines.append(line + "これは次に確認する分析画面の候補であり、改善すべき指標や施策を示すものではありません。")
    if is_reason_question:
        lines.append("この画面の記述統計からは、値が高い・低い理由を特定できません。")
    questions: list[str] = []
    if scope.compare_region:
        questions.append("比較地域と何が違う？")
    questions.append("次に何を見ればいい？")
    if scope.metric_names:
        questions.append(f"{scope.metric_names[0]}の偏差値は？")
    return OverviewFactAnswer("\n".join(lines), tuple(fact.fact_id for fact in fact_pack.facts), tuple(questions[:3]))


def _display_fact_values(values: Mapping[str, object]) -> dict[str, object]:
    displayed = dict(values)
    for field, value in values.items():
        if not isinstance(value, (int, float)) or isinstance(value, bool):
            continue
        if field.endswith("_ratio"):
            displayed[field] = format_rate_percent(float(value), with_sign=field in {
                "diff_from_mean_ratio", "diff_vs_compare_ratio"
            })
        elif field in {"deviation_score", "compare_deviation_score", "reason_deviation_score"}:
            displayed[field] = format_display_number(float(value), role="deviation_score")
    return displayed


_METRIC_CAPABILITIES = frozenset({
    "get_overview_metric_summary", "get_overview_region_metric", "get_overview_compare_diff",
})


def _find_omitted_metrics(execution: OperationPlanExecution, metric_names: Sequence[str]) -> tuple[str, ...]:
    requested: set[str] = set()
    returned: set[str] = set()
    for item in execution.capabilities:
        if item.capability_name not in _METRIC_CAPABILITIES:
            continue
        metric_argument = item.arguments.get("metric")
        if item.capability_name == "get_overview_metric_summary":
            requested.update(metric_names)
        elif isinstance(metric_argument, str):
            requested.add(metric_argument)
        elif isinstance(metric_argument, Sequence):
            requested.update(str(metric) for metric in metric_argument)
        returned.update(str(record.get("metric")) for record in item.records)
    return tuple(metric for metric in metric_names if metric in requested and metric not in returned)


def _finalize_overview_response(response: dict[str, Any], *, omitted_metrics: tuple[str, ...],
                                subject_metric: str | None) -> dict[str, Any]:
    """Add the omitted-metric caveat and the subject marker read back by the next turn."""
    if omitted_metrics:
        response["caveats"] = [
            *response["caveats"],
            "omitted_metrics",
            f"欠損または有効でない値のため除外した指標：{'、'.join(omitted_metrics)}",
        ]
    answer_text = str(response["answer"])
    if subject_metric is not None and not answer_text.startswith("〈"):
        response["answer"] = f"〈{subject_metric}〉について、{answer_text}"
    return response


def generate_overview_structured_answer(*, api_key: str, question: str, intent: OverviewAnswerIntent,
        scope: OverviewScope, requested_strategy: str, snapshot: AnalysisSnapshot,
        sheet_names: Sequence[str], history: Sequence[Mapping[str, object]] = (), model: str = "",
        completion: Callable[..., str] | None = None, current_version: Callable[[], str] | None = None,
        sheet_names_loader: Callable[[], Sequence[str]] | None = None,
        planner: Callable[..., Any] = plan_overview_question,
        diagnostics: dict[str, object] | None = None) -> dict[str, Any]:
    """Execute a server-bound plan and return only facts from the active snapshot."""
    recorded = diagnostics if diagnostics is not None else {}
    version = None if scope.precondition_code == "missing_data" else build_overview_context_version(
        context_version_for_snapshot(snapshot), sheet_names)
    if intent.strategy == "clarification":
        recorded["fallback_reason"] = intent.clarification_code
        return build_overview_clarification_response(intent.clarification_code or "missing_region", scope=scope,
            context_version=version, mentioned_names=intent.mentioned_names)
    if requested_strategy == "out_of_scope":
        return _response("その内容は資料に記載がありません。このツールの使い方や分析結果について質問してください。", "out_of_scope")
    if snapshot.dataframe is None:
        return build_overview_clarification_response("missing_data", scope=scope)
    plan_result = planner(api_key=api_key, question=question, intent=intent, scope=scope,
        requested_strategy=requested_strategy, history=history, model=model,
        completion=completion) if completion is not None else planner(api_key=api_key, question=question,
        intent=intent, scope=scope, requested_strategy=requested_strategy, history=history, model=model)
    recorded.update({"planner_strategy": plan_result.planner_strategy, "subject_ids": plan_result.subject_ids,
                     "evidence_roles": plan_result.evidence_roles, "answer_strategy": plan_result.answer_strategy})
    if not plan_result.is_ready or plan_result.plan is None:
        recorded["fallback_reason"] = plan_result.clarification_code
        return build_overview_clarification_response(plan_result.clarification_code or "goal_clarification",
            scope=scope, context_version=version)
    handlers = build_overview_capability_handlers(snapshot.dataframe, sheet_names=sheet_names,
        is_pca_ready=snapshot.pca_result is not None, is_impact_ready=snapshot.impact_result is not None)
    try:
        execution = execute_operation_plan(plan_result.plan, handlers)
        fact_pack = build_capability_fact_pack(execution, context_version=version or "overview-missing", max_facts=MAX_ANSWER_FACTS)
    except (PlanExecutionError, FactBuildError) as exc:
        code = getattr(exc, "code", "capability_failed")
        recorded["fallback_reason"] = code
        return build_overview_clarification_response(code, scope=scope, context_version=version)
    names = tuple(item.capability_name for item in execution.capabilities)
    recorded["capability_names"] = names
    metric_executions = tuple(item for item in execution.capabilities if item.capability_name in _METRIC_CAPABILITIES)
    if metric_executions and not any(item.records for item in metric_executions):
        recorded["fallback_reason"] = "non_finite_value"
        return build_overview_clarification_response("non_finite_value", scope=scope, context_version=version)
    facts = fact_pack.facts
    text_parts: list[str] = []
    citations: list[dict[str, str]] = []
    for fact in facts:
        value = fact.values
        metric = str(value.get("metric", "指標"))
        if fact.capability_name == "get_overview_region_metric" and "selected_value_ratio" in value:
            position = _format_position(value)
            answer = f"{scope.region}の{metric}は{format_rate_percent(float(value['selected_value_ratio']))}です"
            if position:
                answer += f"（{position}）"
            text_parts.append(answer + "。")
            citations.append({"id": fact.fact_id, "label": f"{scope.region} / {metric} / 指標値"})
            continue
        if fact.capability_name == "get_overview_compare_diff":
            selected = format_rate_percent(float(value["selected_value_ratio"]))
            compared = format_rate_percent(float(value["compare_value_ratio"]))
            difference = value.get("diff_vs_compare_ratio")
            diff_text = format_rate_percent(float(difference), with_sign=True) if isinstance(difference, (int, float)) else "算出不可"
            selected_deviation = value.get("deviation_score")
            compare_deviation = value.get("compare_deviation_score")
            deviations = ""
            if isinstance(selected_deviation, (int, float)) and isinstance(compare_deviation, (int, float)):
                deviations = f"（偏差値{format_display_number(float(selected_deviation), role='deviation_score')} / {format_display_number(float(compare_deviation), role='deviation_score')}）"
            text_parts.append(f"{metric}：{scope.region}{selected}、{scope.compare_region}{compared}、差{diff_text}{deviations}")
            citations.append({"id": fact.fact_id, "label": f"{scope.region}・{scope.compare_region} / {metric} / 比較"})
            continue
        if "selected_value_ratio" in value:
            line = f"{metric}：{format_rate_percent(float(value['selected_value_ratio']))}"
            position = _format_position(value)
            if position: line += f"（{position}）"
        elif "panel" in value:
            line = f"{value['panel']}：{value['screen_location']}で確認できます" if value.get("available") else f"{value['panel']}：必要なシート（{value['required_sheet']}）が無いため表示されません"
        elif "next_screen" in value:
            line = f"次は{value['next_screen']}タブを確認できます（{value['prerequisite_state']}）。"
            if value.get("reason_metric") and value.get("reason_deviation_score") is not None:
                line += f"確認できる指標のうち{value['reason_metric']}の偏差値が{format_display_number(float(value['reason_deviation_score']), role='deviation_score')}で、全地域平均から最も離れています。"
            line += "これは次に確認する分析画面の候補であり、改善すべき指標や施策を示すものではありません。"
        else:
            continue
        text_parts.append(line)
        citations.append({"id": fact.fact_id, "label": "現状把握の結果"})
    answer = "\n".join(text_parts) if text_parts else "該当する指標の結果を取得できませんでした。"
    if intent.is_reason_question:
        answer += "\nこの画面の記述統計からは、値が高い・低い理由を特定できません。関連する要因候補は主成分分析・重回帰分析タブで確認できます（因果関係を示すものではありません）。"
    recorded["fact_ids"] = tuple(fact.fact_id for fact in facts)
    if current_version is not None:
        live_sheets = tuple(sheet_names_loader()) if sheet_names_loader is not None else tuple(sheet_names)
        live_version = build_overview_context_version(current_version(), live_sheets)
        if live_version != version:
            recorded["fallback_reason"] = "stale_context"
            return _response(STALE_CONTEXT_FALLBACK, "overview_structured", context_version=version,
                caveats=("stale_context",))
    deterministic = plan_result.answer_strategy in {"factual", "guidance", "next_candidates"} or "get_overview_available_analyses" in names
    if not deterministic and completion is not None and facts:
        prompt_facts = fact_pack.to_dict()
        for item in prompt_facts["facts"]:
            item["values"] = _display_fact_values(item["values"])
        request = json.dumps({
            "question": question,
            "current_context": {"region": scope.region, "compare_region": scope.compare_region},
            "facts": prompt_facts,
            "response_schema": StructuredAnswerDraft.model_json_schema(),
        }, ensure_ascii=False, separators=(",", ":"))
        try:
            draft = parse_structured_answer(completion(api_key=api_key, model=model,
                prompt=OVERVIEW_ANSWER_PROMPT, user_prompt=request))
            checked = validate_structured_answer(draft, fact_pack, current_context_version=version or "")
        except (TypeError, ValueError):
            recorded["fallback_reason"] = "invalid_structured_answer"
            caveats = tuple(dict.fromkeys((*[limit for fact in facts for limit in fact.limitations], "invalid_structured_answer")))
        else:
            if checked.fallback_answer is None:
                cited = tuple(fact for fact in facts if fact.fact_id in checked.fact_ids)
                answer = checked.answer
                citations = [{"id": fact.fact_id, "label": "現状把握の結果"} for fact in cited]
                caveats = tuple(dict.fromkeys(limit for fact in cited for limit in fact.limitations))
                if checked.rejected_claims:
                    caveats = (*caveats, "omitted_ungrounded_claims")
            else:
                recorded["fallback_reason"] = "all_claims_rejected"
                caveats = tuple(dict.fromkeys((*[limit for fact in facts for limit in fact.limitations], "omitted_ungrounded_claims")))
    elif not deterministic and completion is None:
        caveats = tuple(dict.fromkeys((*[limit for fact in facts for limit in fact.limitations], "invalid_structured_answer")))
    else:
        caveats = tuple(dict.fromkeys(limit for fact in facts for limit in fact.limitations))
    subject_metrics = extract_metric_names(plan_result.subject_ids)
    return _finalize_overview_response(
        _response(answer, "overview_structured", context_version=version, caveats=caveats, citations=citations),
        omitted_metrics=_find_omitted_metrics(execution, scope.metric_names),
        subject_metric=subject_metrics[0] if len(subject_metrics) == 1 else None,
    )
