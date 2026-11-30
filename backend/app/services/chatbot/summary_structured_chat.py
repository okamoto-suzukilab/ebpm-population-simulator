"""Ground Summary answers in capabilities from one analysis snapshot."""

from __future__ import annotations

import json
import re
from collections.abc import Callable, Mapping, Sequence
from typing import Any

from app.services.chatbot.context import AnalysisSnapshot
from app.services.chatbot.labels import FORBIDDEN_TERMS, SCREEN_LABELS, USER_FACING_NAME_INSTRUCTION
from app.services.chatbot.planner.execution import PlanExecutionError, execute_operation_plan
from app.services.chatbot.planner.facts import FactBuildError, build_capability_fact_pack
from app.services.chatbot.planner.goal_planner import GoalPlanningError, plan_question_goal
from app.services.chatbot.planner.summary_capabilities import build_summary_capability_handlers
from app.services.chatbot.planner.summary_knowledge import (
    classify_summary_strong_knowledge_topic,
    resolve_summary_knowledge,
)
from app.services.chatbot.planner.summary_question_planner import (
    build_summary_planning_context,
    plan_summary_fast_path,
    plan_summary_goal,
)
from app.services.chatbot.structured_answer import (
    STALE_CONTEXT_FALLBACK,
    UNGROUNDED_ANSWER_FALLBACK,
    StructuredAnswerDraft,
    _has_prohibited_causal_claim,
    _has_prohibited_policy_assertion,
    parse_structured_answer,
    validate_structured_answer,
)
from app.services.chatbot.summary_sources import SummarySources, build_summary_sources
from app.services.llm.client import chat_completion
from app.services.llm.model_policy import DEFAULT_MODEL
from app.services.llm.prompt_registry import PromptContract, register_prompt


SUMMARY_ANSWER_PROMPT = register_prompt(PromptContract(
    name="chatbot.summary.structured_answer.v1",
    system_prompt=(
        "まとめ画面の質問に、提示されたfactsだけからJSONで回答してください。"
        f"{USER_FACING_NAME_INSTRUCTION}"
        "claimごとに直接裏付けるfact_idsを指定してください。"
        "異なる画面の数値を同一文で大小比較しないでください。"
        "数値・因果関係・施策効果を根拠なく断定しないでください。"
    ),
    max_tokens=900,
    temperature=0.0,
    response_format={"type": "json_object"},
))

_CLARIFICATIONS = {
    "missing_data": "データ読み込み画面でファイルをアップロードしてください。",
    "missing_region": "現状把握画面で地域を選択してください。",
    "missing_impact": "重回帰分析を実行してから、目的変数の結果を確認してください。",
    "missing_target": "重回帰分析画面で目的変数を確認してください。",
}
_GUARANTEED_EFFECT = re.compile(r"必ず(?:改善|向上|増加|減少|解決|効く)")


def _response(answer: str, mode: str, version: str | None, *,
              caveats: Sequence[str] = (), citations: Sequence[Mapping[str, str]] = (),
              suggested: Sequence[str] = (), omitted: int = 0) -> dict[str, Any]:
    return {"answer": answer, "sources": [], "citations": list(citations),
            "caveats": list(caveats), "suggested_questions": list(suggested),
            "answer_mode": mode, "context_version": version,
            "omitted_claim_count": omitted}


def _impact_features(snapshot: AnalysisSnapshot, sources: SummarySources) -> tuple[str, ...]:
    if sources.status_of("impact").status != "ready" or sources.target is None:
        return ()
    result = snapshot.impact_result or {}
    targets = result.get("targets")
    block = targets.get(sources.target) if isinstance(targets, Mapping) else None
    contributions = block.get("contributions") if isinstance(block, Mapping) else None
    labels = contributions.get("labels") if isinstance(contributions, Mapping) else None
    return tuple(item for item in labels if isinstance(item, str) and item) if isinstance(labels, (list, tuple)) else ()


def _caveats(sources: SummarySources) -> tuple[str, ...]:
    return tuple(dict.fromkeys(item.reason_code for item in sources.statuses
                               if item.status != "ready" and item.reason_code is not None))


def _subject_prefix(subject_ids: Sequence[str], sources: SummarySources) -> str:
    names = tuple(dict.fromkeys(subject.removeprefix("feature:") for subject in subject_ids
                                if subject.startswith("feature:")))
    if len(names) == 1:
        return f"〈{names[0]}〉について、"
    if not names and len(subject_ids) == 1 and subject_ids[0] == f"target:{sources.target}":
        return f"〈{sources.target}〉について、"
    return ""


def _safe_claims(checked: Any, facts_by_id: Mapping[str, Any]) -> tuple[str, tuple[dict[str, str], ...], int]:
    lines: list[str] = []
    citations: dict[str, dict[str, str]] = {}
    omitted = 0
    for claim in checked.claims:
        if (any(term.lower() in claim.text.lower() for term in FORBIDDEN_TERMS)
                or _has_prohibited_causal_claim(claim.text)
                or _has_prohibited_policy_assertion(claim.text)
                or _GUARANTEED_EFFECT.search(claim.text)):
            omitted += 1
            continue
        cited = tuple(facts_by_id[identifier] for identifier in claim.fact_ids)
        screens = {
            str(fact.values.get("screen")) for fact in cited
            if fact.values.get("screen") in SCREEN_LABELS
        }
        # Cross-screen numeric comparisons cannot be validated by value alone.
        if len(screens) > 1 and any(char.isdigit() for char in claim.text):
            omitted += 1
            continue
        label = SCREEN_LABELS[next(iter(screens))] if len(screens) == 1 else "まとめ"
        lines.append(f"{label}：{claim.text}")
        for fact in cited:
            citations[fact.fact_id] = {"id": fact.fact_id, "label": f"{label}の結果"}
    return "\n".join(lines), tuple(citations.values()), omitted


_STATUS_TEXT = {
    "ready": "結果を確認できます。",
    "missing": "現在の条件では利用できません。この画面で実行条件を確認してください。",
    "stale": "結果が現在のデータと一致しません。この画面で再実行してください。",
    "mismatch": "結果の地域または目的変数が一致しません。この画面で再実行してください。",
}


def _compose_status_answer(fact_pack: Any, sources: SummarySources) -> tuple[str, tuple[dict[str, str], ...]]:
    subject = f"目的変数〈{sources.target}〉" if sources.target else "目的変数未確認"
    lines = [f"{sources.region}・{subject}の分析状態："]
    citations: list[dict[str, str]] = []
    for fact in fact_pack.facts:
        screen = fact.values.get("screen")
        status = fact.values.get("status")
        if screen not in SCREEN_LABELS or status not in _STATUS_TEXT:
            raise ValueError("invalid Summary analysis status fact")
        label = SCREEN_LABELS[screen]
        lines.append(f"- {label}：{_STATUS_TEXT[status]}")
        citations.append({"id": fact.fact_id, "label": f"{label}の分析状態"})
    return "\n".join(lines), tuple(citations)


def _present_summary_answer(answer: str, prefix: str, cross_screen_from: str | None,
                            referenced_screens: tuple[str, ...]) -> tuple[str, str]:
    if cross_screen_from in SCREEN_LABELS and referenced_screens:
        labels = "・".join(SCREEN_LABELS[screen] for screen in referenced_screens if screen in SCREEN_LABELS)
        if labels:
            return (f"（{SCREEN_LABELS[cross_screen_from]}タブから、{labels}の結果とあわせて回答します）\n"
                    f"{prefix}{answer}"), "cross_screen_structured"
    return prefix + answer, "summary_structured"


def generate_summary_structured_answer(*, api_key: str, question: str,
        snapshot: AnalysisSnapshot, simulation_result: Mapping[str, Any] | None,
        region: str | None, target: str | None,
        history: Sequence[Mapping[str, object]] = (), model: str = DEFAULT_MODEL,
        completion: Callable[..., str] = chat_completion,
        current_version: Callable[[], str] | None = None,
        diagnostics: dict[str, object] | None = None,
        cross_screen_from: str | None = None,
        referenced_screens: tuple[str, ...] = ()) -> dict[str, Any]:
    """Plan, execute, and validate one Summary answer without reading shared state."""
    recorded = diagnostics if diagnostics is not None else {}
    sources = build_summary_sources(snapshot, simulation_result, region=region, target=target)
    version = sources.context_version
    for code, missing in (("missing_data", snapshot.dataframe is None),
                          ("missing_region", sources.status_of("overview").status != "ready")):
        if missing:
            recorded["fallback_reason"] = code
            return _response(_CLARIFICATIONS[code], "summary_clarification", version,
                             caveats=(code,))

    topic = classify_summary_strong_knowledge_topic(question)
    if topic is not None:
        recorded["planner_strategy"] = "general_knowledge"
        entry = resolve_summary_knowledge(topic)
        answer = f"{entry.explanation}\n\n確認ポイント：\n" + "\n".join(f"- {point}" for point in entry.checkpoints)
        return _response(answer, "general_knowledge", version, caveats=_caveats(sources))

    features = _impact_features(snapshot, sources)
    plan = plan_summary_fast_path(question, sources, features)
    if sources.target is None and plan is None:
        code = "missing_impact" if snapshot.impact_result is None else "missing_target"
        recorded["fallback_reason"] = code
        return _response(_CLARIFICATIONS[code], "summary_clarification", version,
                         caveats=(code,))
    subject_ids: tuple[str, ...] = ()
    if plan is not None:
        recorded["planner_strategy"] = "fast_path"
        subject_ids = tuple(
            f"feature:{value}" for operation in plan.operations
            if operation.action == "select" and operation.object == "features"
            for value in operation.values
        )
        if not subject_ids and any(operation.action == "select" and operation.object == "target"
                                   for operation in plan.operations):
            subject_ids = (f"target:{sources.target}",)
    else:
        try:
            context = build_summary_planning_context(sources, features)
            goal = plan_question_goal(api_key=api_key, question=question, context=context,
                                      history=history, model=model, completion=completion)
            subject_ids = goal.subject_ids
            plan = plan_summary_goal(goal, sources, features)
            recorded["planner_strategy"] = goal.strategy.value
        except (GoalPlanningError, ValueError, RuntimeError):
            recorded["fallback_reason"] = "invalid_goal"
            return _response(UNGROUNDED_ANSWER_FALLBACK, "summary_clarification", version,
                             caveats=(*_caveats(sources), "invalid_goal"))

    try:
        handlers = build_summary_capability_handlers(sources, snapshot, simulation_result)
        execution = execute_operation_plan(plan, handlers)
        fact_pack = build_capability_fact_pack(execution, context_version=version, max_facts=60)
    except (PlanExecutionError, FactBuildError, ValueError) as exc:
        recorded["fallback_reason"] = getattr(exc, "code", "capability_failed")
        return _response(UNGROUNDED_ANSWER_FALLBACK, "summary_structured", version,
                         caveats=(*_caveats(sources), getattr(exc, "code", "capability_failed")))

    if not fact_pack.facts:
        recorded["fallback_reason"] = "missing_facts"
        return _response(UNGROUNDED_ANSWER_FALLBACK, "summary_structured", version,
                         caveats=(*_caveats(sources), "missing_facts"))
    recorded["capability_names"] = tuple(item.capability_name for item in execution.capabilities)
    recorded["fact_ids"] = tuple(fact.fact_id for fact in fact_pack.facts)
    if recorded["capability_names"] == ("get_summary_analysis_status",):
        if current_version is not None and current_version() != version:
            recorded["fallback_reason"] = "stale_context"
            return _response(STALE_CONTEXT_FALLBACK, "summary_structured", version,
                             caveats=("stale_context",))
        try:
            answer, citations = _compose_status_answer(fact_pack, sources)
        except ValueError:
            recorded["fallback_reason"] = "invalid_status_fact"
            return _response(UNGROUNDED_ANSWER_FALLBACK, "summary_structured", version,
                             caveats=(*_caveats(sources), "invalid_status_fact"))
        answer, mode = _present_summary_answer(answer, _subject_prefix(subject_ids, sources),
                                               cross_screen_from, referenced_screens)
        return _response(answer, mode, version, caveats=_caveats(sources), citations=citations)
    request = json.dumps({"question": question, "facts": fact_pack.to_dict(),
                          "response_schema": StructuredAnswerDraft.model_json_schema()},
                         ensure_ascii=False, separators=(",", ":"))
    try:
        draft = parse_structured_answer(completion(api_key=api_key, model=model,
            prompt=SUMMARY_ANSWER_PROMPT, user_prompt=request))
        checked = validate_structured_answer(draft, fact_pack, current_context_version=version)
    except (TypeError, ValueError, RuntimeError):
        if current_version is not None and current_version() != version:
            recorded["fallback_reason"] = "stale_context"
            return _response(STALE_CONTEXT_FALLBACK, "summary_structured", version,
                             caveats=("stale_context",))
        recorded["fallback_reason"] = "invalid_structured_answer"
        return _response(UNGROUNDED_ANSWER_FALLBACK, "summary_structured", version,
                         caveats=(*_caveats(sources), "invalid_structured_answer"))

    if current_version is not None and current_version() != version:
        recorded["fallback_reason"] = "stale_context"
        return _response(STALE_CONTEXT_FALLBACK, "summary_structured", version,
                         caveats=("stale_context",))
    facts_by_id = {fact.fact_id: fact for fact in fact_pack.facts}
    answer, citations, extra_omitted = _safe_claims(checked, facts_by_id)
    if not answer:
        recorded["fallback_reason"] = "all_claims_rejected"
        return _response(UNGROUNDED_ANSWER_FALLBACK, "summary_structured", version,
                         caveats=(*_caveats(sources), "omitted_ungrounded_claims"),
                         omitted=len(draft.claims))
    prefix = _subject_prefix(subject_ids, sources)
    answer, mode = _present_summary_answer(answer, prefix, cross_screen_from, referenced_screens)
    return _response(answer, mode, version,
                     caveats=(*_caveats(sources), *(("omitted_ungrounded_claims",)
                                                   if checked.rejected_claims or extra_omitted else ())),
                     citations=citations, suggested=draft.suggested_questions,
                     omitted=len(draft.claims) - len(checked.claims) + extra_omitted)
