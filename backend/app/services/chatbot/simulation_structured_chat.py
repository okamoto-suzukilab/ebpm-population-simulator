"""End-to-end grounded question answering for one stored Simulation result."""

from __future__ import annotations

import hashlib
import json
import math
import re
from collections.abc import Callable, Mapping, Sequence
from typing import Any

from pydantic import ValidationError

from app.services.chatbot.context import (
    AnalysisSnapshot,
    context_version_for_snapshot,
    current_context_version,
    snapshot_analysis_state,
)
from app.services.chatbot.answer.display import (
    display_role_for_change,
    format_display_number,
    resolve_display_digits,
)
from app.services.chatbot.planner.execution import (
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
from app.services.chatbot.planner.simulation_capabilities import (
    build_simulation_capability_handlers,
)
from app.services.chatbot.planner.simulation_change_catalog import (
    ALL_CHANGES,
    SimulationChangeCatalog,
    build_simulation_change_catalog,
)
from app.services.chatbot.planner.simulation_knowledge import (
    classify_definite_knowledge_topic,
    classify_weak_knowledge_topic,
    resolve_simulation_knowledge,
)
from app.services.chatbot.planner.simulation_question_intent import (
    SimulationAnswerIntent,
    resolve_simulation_answer_intent,
)
from app.services.chatbot.planner.simulation_question_planner import (
    plan_simulation_question,
)
from app.services.chatbot.simulation_fact_answer import (
    SimulationFactAnswer,
    compose_simulation_fact_answer,
)
from app.services.chatbot.structured_answer import (
    StructuredAnswerDraft,
    parse_structured_answer,
    validate_structured_answer,
)
from app.services.data_processor import get_stored_simulation_result
from app.services.chatbot.labels import (
    USER_FACING_NAME_INSTRUCTION,
    format_fact_citation_label,
)
from app.services.llm.client import chat_completion
from app.services.llm.model_policy import DEFAULT_MODEL
from app.services.llm.prompt_registry import PromptContract, register_prompt


MAX_ANSWER_FACTS = 60
_REGION_RE = re.compile(r"[一-龥ぁ-んァ-ヶー]{1,12}(?:都|道|府|県|市|区|町|村)")
_KNOWN_TARGETS = (
    "人口増減率", "社会増減率", "自然増減率", "転入率", "転出率", "出生率", "死亡率"
)

SIMULATION_ANSWER_PROMPT = register_prompt(
    PromptContract(
        name="chatbot.simulation.structured_answer.v1",
        system_prompt=(
            "保存済みwhat-if結果を、提示されたfactsだけから説明してください。"
            f"{USER_FACING_NAME_INSTRUCTION}"
            "JSONだけを返し、各claimには直接裏付けるfact_idsを付けてください。"
            "変更前予測値、実測値、変更後試算値、指定変更量、個別変化量、総変化量を混同せず、"
            "理由を問われた場合は、model_coefficientとmodel_input_deltaの積がprediction_deltaになる"
            "モデル上の計算関係を説明し、share_of_totalは総変化量に占める比率として扱ってください。"
            "model_input_scaleを明記し、統計的関連を現実の因果関係へ言い換えないでください。"
            "数値と単位を同じclaimに含めてください。因果効果や実現後の結果を保証しないでください。"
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
ResultLoaderCallable = Callable[[], dict[str, Any] | None]


def simulation_context_version(
    analysis_context_version: str,
    simulation_result: Mapping[str, Any],
) -> str:
    payload = json.dumps(
        dict(simulation_result),
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
        default=str,
    )
    digest = hashlib.sha256(
        f"{analysis_context_version}\n{payload}".encode("utf-8")
    ).hexdigest()[:16]
    return f"simulation-{digest}"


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
    entry = resolve_simulation_knowledge(topic)
    checkpoints = "\n".join(f"- {item}" for item in entry.checkpoints)
    response = _base_response(
        f"{entry.explanation}\n\n確認ポイント：\n{checkpoints}",
        answer_mode="simulation_general_guidance",
    )
    response["citations"] = [{
        "id": f"simulation-method:knowledge:{topic}",
        "label": f"シミュレーションの一般知識 / {entry.topic}",
    }]
    response["caveats"] = [
        "一般的なwhat-ifシミュレーションの説明であり、現在の個別試算を断定するものではありません。"
    ]
    response["suggested_questions"] = [
        "変更前と変更後の予測値を教えて",
        "何を変更した試算ですか？",
        "予測変化量は政策効果を保証しますか？",
    ]
    return response


def _result_text(result: Mapping[str, Any], field: str) -> str | None:
    value = result.get(field)
    if not isinstance(value, str) or not value.strip():
        return None
    return value.strip()


def _resolve_result_scope(
    message: str,
    result: Mapping[str, Any],
    current_region: str | None,
    current_target: str | None,
) -> tuple[str | None, str | None]:
    result_region = _result_text(result, "region")
    result_target = _result_text(result, "target")
    if result_region is None or result_target is None:
        return None, None
    selected_region = str(current_region or "").strip()
    selected_target = str(current_target or "").strip()
    mentioned_regions = tuple(dict.fromkeys(_REGION_RE.findall(message)))
    mentioned_targets = tuple(target for target in _KNOWN_TARGETS if target in message)
    if selected_region and selected_region != result_region:
        return None, result_target
    if selected_target and selected_target != result_target:
        return result_region, None
    if mentioned_regions and mentioned_regions != (result_region,):
        return None, result_target
    if mentioned_targets and mentioned_targets != (result_target,):
        return result_region, None
    return result_region, result_target


def _clarification_response(
    *,
    context_version: str | None,
    region: str | None,
    target: str | None,
    catalog: SimulationChangeCatalog | None = None,
    intent: SimulationAnswerIntent | None = None,
) -> dict[str, Any]:
    if region is None:
        answer = "質問の地域が保存済みシミュレーション結果と一致するか確認してください。"
    elif target is None:
        answer = "質問の目的変数が保存済みシミュレーション結果と一致するか確認してください。"
    elif intent is not None and intent.clarification_code == "unknown_change_target":
        name = intent.candidate_names[0] if intent.candidate_names else "その対象"
        candidates = "、".join(catalog.canonical_names() if catalog else ()) or "ありません"
        answer = f"{name}は、この試算で変更した対象に含まれていません。変更したのは{candidates}です。"
    elif intent is not None and intent.clarification_code == "ambiguous_change_target":
        name = intent.candidate_names[0] if intent.candidate_names else "その名前"
        answer = f"{name}は説明変数と主成分ラベルの両方にあります。どちらを確認しますか？"
    elif intent is not None and intent.clarification_code == "unresolved_change_target":
        candidates = "、".join(catalog.canonical_names() if catalog else ()) or "ありません"
        answer = f"どの説明変数・主成分について確認しますか？ 変更したのは{candidates}です。"
    else:
        answer = f"{region}の{target}について、どの内容（変更前後・変更入力・予測変化量）を確認しますか？"
    response = _base_response(answer, answer_mode="simulation_clarification")
    response["context_version"] = context_version
    if region and target:
        names = catalog.canonical_names() if catalog else ()
        if intent is not None and intent.clarification_code in {
            "unknown_change_target", "ambiguous_change_target", "unresolved_change_target"
        } and names:
            response["suggested_questions"] = [
                f"{name}はどのように変更しましたか？" for name in names[:3]
            ]
        else:
            response["suggested_questions"] = [
                f"{region}の{target}の変更前と変更後の予測値を教えて",
                "何を変更した試算ですか？",
                f"{names[0]}はどのように変更しましたか？" if names else "目的変数の予測変化量を教えて",
            ]
    return response


def _answer_request(
    question: str,
    planning: QuestionPlanningResult,
    fact_pack: CapabilityFactPack,
) -> str:
    displayed_facts = fact_pack.to_dict()
    values_by_role: dict[str, list[float]] = {}
    for raw_fact in fact_pack.facts:
        raw_values = raw_fact.values
        for field, role in (
            ("value_before", "value_before"),
            ("value_after", "value_after"),
            ("prediction_delta", "prediction_delta"),
            ("delta", "total_delta"),
            ("before_predicted", "before_predicted"),
            ("before_actual", "before_actual"),
            ("after", "after"),
        ):
            raw_value = raw_values.get(field)
            if isinstance(raw_value, (int, float)) and not isinstance(raw_value, bool):
                values_by_role.setdefault(role, []).append(float(raw_value))
        requested = raw_values.get("requested_change")
        if isinstance(requested, (int, float)) and not isinstance(requested, bool):
            values_by_role.setdefault(
                display_role_for_change(raw_values.get("mode")), []
            ).append(float(requested))
    extra_digits = resolve_display_digits(values_by_role)
    for fact in displayed_facts["facts"]:
        values = fact.get("values", {})
        mode = values.get("mode")
        for field, role, with_sign in (
            ("requested_change", display_role_for_change(mode), False),
            ("value_before", "value_before", False),
            ("value_after", "value_after", False),
            ("prediction_delta", "prediction_delta", True),
            ("delta", "total_delta", True),
            ("before_predicted", "before_predicted", False),
            ("before_actual", "before_actual", False),
            ("after", "after", False),
            ("model_coefficient", "ratio", True),
            ("model_input_delta", "ratio", True),
            ("reference_mean", "value_before", False),
            ("share_of_total", "ratio", True),
        ):
            value = values.get(field)
            if isinstance(value, (int, float)) and not isinstance(value, bool):
                values[field] = format_display_number(
                    float(value),
                    role=role,
                    with_sign=with_sign,
                    extra_digits=extra_digits.get(role, 0),
                )
    return json.dumps({
        "question": question,
        "operation_plan": planning.plan.model_dump(mode="json"),
        "facts": displayed_facts,
        "response_schema": StructuredAnswerDraft.model_json_schema(),
        "required_response": {
            "context_version": fact_pack.context_version,
            "claims": [{"text": "factだけで裏付けられる短い文", "fact_ids": ["提示済みID"]}],
            "caveats": ["factsのlimitationsにある注意"],
            "suggested_questions": ["このfactsから続けて確認できる質問"],
        },
    }, ensure_ascii=False, separators=(",", ":"))


def _fact_label(fact: CapabilityFact) -> str:
    values = fact.values
    if fact.capability_name == "get_simulation_before_after":
        return f"{values.get('region')} / {values.get('target')} / 変更前後"
    if fact.capability_name == "get_simulation_changed_inputs":
        return f"{values.get('region')} / {values.get('label')} / 変更入力"
    if fact.capability_name == "get_simulation_prediction_delta":
        return f"{values.get('region')} / {values.get('target')} / 予測変化量"
    return format_fact_citation_label(fact.fact_id)


def _cited_facts(
    fact_pack: CapabilityFactPack,
    fact_ids: Sequence[str],
) -> tuple[CapabilityFact, ...]:
    by_id = {fact.fact_id: fact for fact in fact_pack.facts}
    return tuple(by_id[fact_id] for fact_id in fact_ids if fact_id in by_id)


def _current_scenario_version(
    *,
    current_version: ContextVersionCallable,
    result_loader: ResultLoaderCallable,
) -> str:
    result = result_loader()
    if not isinstance(result, Mapping):
        return "simulation-result-missing"
    return simulation_context_version(current_version(), result)


def _stale_response(context_version: str) -> dict[str, Any]:
    response = _base_response(
        "分析結果または試算条件が更新されたため、もう一度質問してください。",
        answer_mode="simulation_structured",
    )
    response["caveats"] = ["stale_simulation_result"]
    response["context_version"] = context_version
    return response


def _response_from_fact_answer(
    answer: SimulationFactAnswer,
    fact_pack: CapabilityFactPack,
    *,
    omitted_claim_count: int = 0,
) -> dict[str, Any]:
    cited = _cited_facts(fact_pack, answer.fact_ids)
    response = _base_response(answer.answer_text, answer_mode="simulation_structured")
    response["citations"] = [
        {"id": fact.fact_id, "label": _fact_label(fact)} for fact in cited
    ]
    response["caveats"] = list(answer.caveats)
    response["suggested_questions"] = list(answer.suggested_questions[:3])
    response["context_version"] = fact_pack.context_version
    response["omitted_claim_count"] = omitted_claim_count
    return response


def _answer_satisfies_intent(
    text: str,
    fact_pack: CapabilityFactPack,
    intent: SimulationAnswerIntent,
) -> bool:
    fragments: list[str] = []
    numeric_values: list[float] = []
    before = next((
        fact for fact in fact_pack.facts
        if fact.capability_name == "get_simulation_before_after"
    ), None)
    if before is not None:
        roles = {
            "before_predicted": ("変更前", "before_predicted"),
            "before_actual": ("実測", "before_actual"),
            "after": ("変更後", "after"),
        }
        for role, (label, field) in roles.items():
            if role in intent.requested_roles:
                fragments.append(label)
                value = before.values.get(field)
                if isinstance(value, (int, float)) and not isinstance(value, bool):
                    numeric_values.append(float(value))
    for fact in fact_pack.facts:
        if fact.capability_name == "get_simulation_changed_inputs":
            fragments.append(str(fact.values.get("feature") or f"PC{fact.values.get('component')}"))
        elif fact.capability_name == "get_simulation_prediction_delta":
            value = fact.values.get("delta")
            if isinstance(value, (int, float)) and not isinstance(value, bool):
                numeric_values.append(float(value))
    return all(fragment in text for fragment in fragments) and all(
        _answer_mentions_numeric_value(text, value) for value in numeric_values
    )


def _answer_mentions_numeric_value(text: str, expected: float) -> bool:
    for match in re.finditer(r"(?<![A-Za-z\d.])([+\-\u2212]?\d[\d,]*(?:\.\d+)?)(?![A-Za-z\d.])", text):
        token = match.group(1).replace(",", "").replace("\u2212", "-")
        mentioned = float(token)
        decimals = len(token.rsplit(".", 1)[1]) if "." in token else 0
        tolerance = 0.5 * (10 ** -decimals) + 1e-12
        if math.isclose(mentioned, expected, rel_tol=0.0, abs_tol=tolerance):
            return True
    return False


def generate_simulation_structured_answer(
    *,
    api_key: str,
    message: str,
    current_region: str | None = None,
    current_target: str | None = None,
    history: Sequence[Mapping[str, object]] = (),
    model: str = DEFAULT_MODEL,
    planner: PlanningCallable = plan_simulation_question,
    completion: CompletionCallable = chat_completion,
    snapshotter: SnapshotCallable = snapshot_analysis_state,
    current_version: ContextVersionCallable = current_context_version,
    result_loader: ResultLoaderCallable = get_stored_simulation_result,
    diagnostics: dict[str, object] | None = None,
) -> dict[str, Any]:
    """Resolve intent, execute exact capabilities, and return a grounded answer."""

    if not isinstance(api_key, str) or not api_key.strip():
        raise ValueError("APIキーが無効です。")
    if not isinstance(message, str) or not message.strip():
        raise ValueError("メッセージが空です。")
    question = message.strip()

    definite_topic = classify_definite_knowledge_topic(question)
    if definite_topic is not None:
        return _general_knowledge_response(definite_topic)

    snapshot = snapshotter()
    analysis_version = context_version_for_snapshot(snapshot)
    result = result_loader()
    if snapshot.pca_result is None or snapshot.impact_result is None:
        response = _base_response(
            "シミュレーションの前提が未実行です。先にPCAとImpact分析を実行してください。",
            answer_mode="simulation_structured",
        )
        response["context_version"] = analysis_version
        return response
    if not isinstance(result, Mapping):
        response = _base_response(
            "保存済みのシミュレーション結果がありません。条件を設定して試算を実行してください。",
            answer_mode="simulation_structured",
        )
        response["context_version"] = analysis_version
        return response
    if result.get("context_version") != analysis_version:
        if diagnostics is not None:
            diagnostics["fallback_reason"] = "stale_simulation_result"
        response = _base_response(
            "分析結果が更新されたため、保存済みシミュレーションを再実行してください。",
            answer_mode="simulation_structured",
        )
        response["caveats"] = ["stale_simulation_result"]
        response["context_version"] = analysis_version
        return response

    scenario_version = simulation_context_version(analysis_version, result)
    region, target = _resolve_result_scope(
        question, result, current_region, current_target
    )
    catalog = build_simulation_change_catalog(result)
    if region is None or target is None:
        return _clarification_response(
            context_version=scenario_version,
            region=region,
            target=target,
            catalog=catalog,
        )

    intent = resolve_simulation_answer_intent(
        question,
        region=region,
        target=target,
        catalog=catalog,
    )
    weak_topic = classify_weak_knowledge_topic(question)
    explicitly_selected = any(
        change_id != ALL_CHANGES for change_id in intent.change_ids
    )
    if weak_topic is not None and not explicitly_selected:
        return _general_knowledge_response(weak_topic)
    planning = planner(
        api_key=api_key,
        question=question,
        current_region=region,
        current_target=target,
        catalog=catalog,
        history=history,
        model=model,
        completion=completion,
    )
    if planning.answer_strategy in {"factual", "interpretive"}:
        intent = SimulationAnswerIntent(
            strategy=planning.answer_strategy,
            change_ids=planning.subject_ids,
            requested_roles=planning.evidence_roles,
        )
        if diagnostics is not None:
            diagnostics["answer_strategy"] = planning.answer_strategy
    try:
        execution = execute_operation_plan(
            planning.plan,
            build_simulation_capability_handlers(result),
        )
    except PlanExecutionError as exc:
        if diagnostics is not None:
            diagnostics["fallback_reason"] = exc.code
        response = _clarification_response(
            context_version=scenario_version,
            region=region,
            target=target,
            catalog=catalog,
            intent=intent,
        )
        response["caveats"] = [exc.code]
        return response
    except ValueError:
        if diagnostics is not None:
            diagnostics["fallback_reason"] = "invalid_simulation_result"
        response = _base_response(
            "保存済みシミュレーション結果を安全に読み取れませんでした。試算を再実行してください。",
            answer_mode="simulation_structured",
        )
        response["caveats"] = ["invalid_simulation_result"]
        response["context_version"] = scenario_version
        return response

    if diagnostics is not None:
        diagnostics["capability_names"] = tuple(
            item.capability_name for item in execution.capabilities
        )
    if not planning.ready:
        return _clarification_response(
            context_version=scenario_version,
            region=region,
            target=target,
            catalog=catalog,
            intent=intent,
        )
    if tuple(item.capability_name for item in execution.capabilities) != planning.capability_names:
        if diagnostics is not None:
            diagnostics["fallback_reason"] = "execution_target_mismatch"
        response = _base_response(
            "質問の実行計画を安全に確認できなかったため、回答を控えました。もう一度質問してください。",
            answer_mode="simulation_structured",
        )
        response["caveats"] = ["execution_target_mismatch"]
        response["context_version"] = scenario_version
        return response
    try:
        fact_pack = build_capability_fact_pack(
            execution,
            context_version=scenario_version,
            max_facts=MAX_ANSWER_FACTS,
        )
    except FactBuildError as exc:
        if diagnostics is not None:
            diagnostics["fallback_reason"] = exc.code
        response = _base_response(
            "回答に必要なシミュレーション根拠が形式または件数の条件を満たしませんでした。",
            answer_mode="simulation_structured",
        )
        response["caveats"] = [exc.code]
        response["context_version"] = scenario_version
        return response

    fact_answer = compose_simulation_fact_answer(fact_pack, intent)
    if intent.strategy == "factual":
        if _current_scenario_version(
            current_version=current_version,
            result_loader=result_loader,
        ) != scenario_version:
            return _stale_response(scenario_version)
        return _response_from_fact_answer(fact_answer, fact_pack)

    raw_answer = completion(
        api_key=api_key,
        model=model,
        prompt=SIMULATION_ANSWER_PROMPT,
        user_prompt=_answer_request(question, planning, fact_pack),
    )
    try:
        draft = parse_structured_answer(raw_answer)
    except (TypeError, ValueError, ValidationError):
        if diagnostics is not None:
            diagnostics["fallback_reason"] = "invalid_structured_answer"
        if _current_scenario_version(
            current_version=current_version,
            result_loader=result_loader,
        ) != scenario_version:
            return _stale_response(scenario_version)
        return _response_from_fact_answer(fact_answer, fact_pack)

    current_scenario = _current_scenario_version(
        current_version=current_version,
        result_loader=result_loader,
    )
    checked = validate_structured_answer(
        draft,
        fact_pack,
        current_context_version=current_scenario,
    )
    if current_scenario != scenario_version:
        return _stale_response(scenario_version)
    if checked.fallback_answer is not None or not _answer_satisfies_intent(
        checked.answer, fact_pack, intent
    ):
        if diagnostics is not None:
            diagnostics["fallback_reason"] = (
                "all_claims_rejected"
                if checked.fallback_answer is not None
                else "answer_did_not_satisfy_intent"
            )
        return _response_from_fact_answer(
            fact_answer,
            fact_pack,
            omitted_claim_count=len(checked.rejected_claims),
        )

    cited = _cited_facts(fact_pack, checked.fact_ids)
    response = _base_response(checked.answer, answer_mode="simulation_structured")
    response["citations"] = [
        {"id": fact.fact_id, "label": _fact_label(fact)} for fact in cited
    ]
    response["caveats"] = list(dict.fromkeys(
        limitation for fact in cited for limitation in fact.limitations
    ))
    if checked.rejected_claims:
        response["caveats"].append("omitted_ungrounded_claims")
    response["suggested_questions"] = list(draft.suggested_questions[:3])
    response["context_version"] = scenario_version
    response["omitted_claim_count"] = len(checked.rejected_claims)
    return response
