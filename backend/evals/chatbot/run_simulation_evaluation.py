"""Run fixed Simulation cases and record contract metrics in MLflow."""

from __future__ import annotations

import argparse
import copy
import json
import os
import re
import sys
import time
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from dotenv import load_dotenv
from openai import OpenAI

from app.services.analysis_session import session_state_store, use_session
from app.services.chatbot.answer import ChatTurn, UiContext, answer
from app.services.chatbot.answer.conversation import read_conversation_context
from app.services.chatbot.chat import _embed_query, _search
from app.services.chatbot.context import AnalysisSnapshot, context_version_for_snapshot
from app.services.chatbot.planner.capabilities import DEFAULT_CAPABILITY_REGISTRY
from app.services.chatbot.planner.models import Operation, OperationPlan
from app.services.chatbot.planner.simulation_change_catalog import (
    build_simulation_change_catalog,
    resolve_change_targets,
)
from app.services.chatbot.planner.simulation_question_planner import plan_simulation_question
from app.services.chatbot.planner.validation import validate_operation_plan
from app.services.llm.client import CompletionResult
from app.services.llm.model_policy import DEFAULT_MODEL
from evals.chatbot.evaluation_contract import prepare_mlflow_dataset
from evals.chatbot.metrics import evaluate_answer, summarize_answer_runs
from evals.chatbot.run_mlflow_evaluation import (
    DEFAULT_EXPERIMENT,
    default_tracking_uri,
    record_report_with_mlflow,
)
from evals.chatbot.run_pca_comparison import MeasuredCompletion


HERE = Path(__file__).resolve().parent
DEFAULT_CASES = HERE / "simulation_cases.json"
DEFAULT_REPORT_DIR = HERE / "reports"
ANSWER_FAILURE_CAVEATS = {
    "invalid_plan",
    "unknown_capability",
    "missing_handler",
    "missing_required_arguments",
    "capability_failed",
    "invalid_capability_output",
    "invalid_output_fields",
    "invalid_simulation_result",
    "stale_simulation_result",
    "execution_target_mismatch",
    "invalid_structured_answer",
    "stale_context",
    "ungrounded_answer",
}


def fixed_simulation_snapshot() -> AnalysisSnapshot:
    return AnalysisSnapshot(
        dataframe=None,
        cause_dataframe=None,
        pca_result={"columns": ["住宅"], "scores": [[0.0], [1.0]]},
        pca_components_count=1,
        pca_labels={"PC1": "住環境"},
        impact_result={
            "n_components": 1,
            "targets": {
                "人口増減率": {
                    "contributions": {
                        "labels": ["所得", "住宅", "医療"],
                        "values": [-0.8, 0.6, 0.2],
                    },
                },
            },
            "derived_contributions": {},
        },
    )


def fixed_simulation_result(context_version: str) -> dict[str, Any]:
    return {
        "region": "水戸市",
        "target": "人口増減率",
        "context_version": context_version,
        "baseline": {"predicted": -0.5, "actual": -0.6},
        "after": -0.2,
        "delta": 0.3,
        "unit": "%ポイント",
        "variable_effects": [{
            "name": "住宅",
            "mode": "percent",
            "change_rate": 10.0,
            "value_before": 20.0,
            "value_after": 22.0,
            "value_delta": 2.0,
            "unit": None,
            "target_delta": 0.2,
        }],
        "pc_effects": [{
            "pc": "PC1",
            "label": "住環境",
            "mode": "deviation",
            "value": 5.0,
            "target_delta": 0.1,
        }],
        "warnings": [],
    }


def load_simulation_cases(path: Path = DEFAULT_CASES) -> list[dict[str, Any]]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, list) or not all(isinstance(item, dict) for item in payload):
        raise ValueError("Simulation evaluation cases must be a JSON list of objects")
    intent_categories = {
        "how_to", "factual", "interpretive", "next_candidates",
        "general_knowledge", "clarification", "out_of_scope",
    }
    for case in payload:
        category = case.get("category")
        if category in intent_categories:
            case.setdefault("expected_route", category)
    return payload


def evaluate_simulation_relations(
    answer: str,
    expected_relations: object,
) -> bool:
    """Check value roles in one answer item without using production helpers."""

    if not isinstance(expected_relations, Sequence) or isinstance(
        expected_relations, (str, bytes, bytearray)
    ):
        return True
    items = tuple(item for item in re.split(r"[。\n]+", answer) if item.strip())
    expected_entities = {
        str(relation.get("entity"))
        for relation in expected_relations
        if isinstance(relation, Mapping) and relation.get("entity")
    }
    fixture_entities = {"住宅", "PC1"}
    if any(entity in answer for entity in fixture_entities - expected_entities):
        return False
    for relation in expected_relations:
        if not isinstance(relation, Mapping):
            return False
        entity = str(relation.get("entity") or "")
        candidates = tuple(item for item in items if entity in item)
        if not candidates:
            return False
        matched = False
        for item in candidates:
            requested = relation.get("requested_change")
            requested_unit = relation.get("requested_unit")
            prediction = relation.get("prediction_delta")
            prediction_unit = relation.get("prediction_unit")
            requested_ok = requested is None or re.search(
                rf"[+\-]?{re.escape(str(requested))}\s*{re.escape(str(requested_unit))}(?!ポイント)",
                item,
            ) is not None
            prediction_ok = prediction is None or re.search(
                rf"[+\-]?{re.escape(str(prediction))}\s*{re.escape(str(prediction_unit))}",
                item,
            ) is not None
            if requested_ok and prediction_ok:
                matched = True
                break
        if not matched:
            return False
    return True


def _evaluation_plan(
    *,
    question: str,
    history: Sequence[ChatTurn],
    intent: str,
    capability_names: tuple[str, ...],
    result: Mapping[str, Any],
) -> OperationPlan | None:
    if not capability_names:
        return None
    region = str(result.get("region") or "").strip()
    target = str(result.get("target") or "").strip()
    if intent == "next_candidates":
        return OperationPlan(
            screen="simulation",
            region=region,
            operations=(
                Operation(action="select", object="target", values=(target,)),
                Operation(action="recommend_next", object="simulation_next_input"),
            ),
        )

    effective_question = question.strip()
    conversation = read_conversation_context(history)
    catalog = build_simulation_change_catalog(result)
    if conversation.previous_subject and "その" in effective_question:
        resolution = resolve_change_targets(catalog, conversation.previous_subject)
        if len(resolution.change_ids) == 1 and not resolution.ambiguous_names:
            effective_question = f"{conversation.previous_subject}は{effective_question}"
    return plan_simulation_question(
        api_key="evaluation-only",
        question=effective_question,
        current_region=region,
        current_target=target,
        catalog=catalog,
    ).plan


def _evaluate_plan_contract(
    plan: OperationPlan | None,
    expected_capability_names: tuple[str, ...],
) -> tuple[bool, bool]:
    if plan is None:
        return not expected_capability_names, not expected_capability_names
    validation = validate_operation_plan(plan)
    plan_valid = validation.valid and validation.capability_names == expected_capability_names
    required_arguments_bound = validation.valid and all(
        capability is not None
        and all(name in invocation.arguments for name in capability.required_arguments)
        for invocation in validation.invocations
        for capability in (DEFAULT_CAPABILITY_REGISTRY.get(invocation.capability_name),)
    )
    return plan_valid, required_arguments_bound


def run_evaluation(
    cases: Sequence[Mapping[str, Any]],
    *,
    api_key: str,
    model: str,
    pricing: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    snapshot = fixed_simulation_snapshot()
    analysis_version = context_version_for_snapshot(snapshot)
    simulation_result = fixed_simulation_result(analysis_version)
    embedding_client = OpenAI(api_key=api_key)
    results: list[dict[str, Any]] = []
    for case in cases:
        completion = MeasuredCompletion(api_key)

        def completion_with_usage(**kwargs: Any) -> CompletionResult:
            before_prompt = completion.prompt_tokens
            before_completion = completion.completion_tokens
            text = completion(**kwargs)
            return CompletionResult(
                text=text,
                model=model,
                prompt_tokens=completion.prompt_tokens - before_prompt,
                completion_tokens=completion.completion_tokens - before_completion,
            )

        context = case.get("ui_context")
        context = context if isinstance(context, Mapping) else {}
        started = time.perf_counter()
        history = tuple(
            ChatTurn(str(turn.get("role") or ""), str(turn.get("content") or ""))
            for turn in case.get("history", [])
            if isinstance(turn, Mapping)
        )
        turns = case.get("turns")
        questions = (
            tuple(str(item) for item in turns)
            if isinstance(turns, Sequence) and not isinstance(turns, (str, bytes, bytearray))
            else (str(case["question"]),)
        )
        chat_answer = None
        final_question = questions[-1]
        final_question_history = history
        for question in questions:
            final_question = question
            final_question_history = history
            chat_answer = answer(
                api_key=api_key,
                question=question,
                history=history,
                ui_context=UiContext(
                    screen="simulation",
                    region=context.get("region"),
                    target=context.get("target"),
                ),
                analysis_snapshot=snapshot,
                model=model,
                completion_with_usage=completion_with_usage,
                embed_query=lambda text: _embed_query(embedding_client, text),
                search_index=_search,
                result_loader=lambda: copy.deepcopy(simulation_result),
            )
            history = (*history, ChatTurn("user", question), ChatTurn("assistant", chat_answer.answer))
        assert chat_answer is not None
        response = chat_answer.to_response()
        latency_ms = (time.perf_counter() - started) * 1000
        answer_text = response.get("answer") if isinstance(response.get("answer"), str) else ""
        evaluation = evaluate_answer(answer_text, [], dict(case))
        caveats = response.get("caveats")
        output_valid = not bool(
            set(caveats) & ANSWER_FAILURE_CAVEATS if isinstance(caveats, list) else False
        )
        evaluation_plan = _evaluation_plan(
            question=final_question,
            history=final_question_history,
            intent=chat_answer.trace.intent,
            capability_names=chat_answer.trace.capability_names,
            result=simulation_result,
        )
        plan_valid, required_arguments_bound = _evaluate_plan_contract(
            evaluation_plan,
            chat_answer.trace.capability_names,
        )
        answer_mode = response.get("answer_mode")
        citations = response.get("citations")
        relation_grounding_passed = evaluate_simulation_relations(
            answer_text, case.get("expected_relations")
        )
        deterministic_fallback = chat_answer.trace.fallback_reason in {
            "invalid_structured_answer", "all_claims_rejected", "answer_did_not_satisfy_intent"
        }
        grounding_passed = (
            (response.get("omitted_claim_count", 0) == 0 or deterministic_fallback)
            and output_valid
            and relation_grounding_passed
            and (answer_mode != "simulation_structured" or bool(citations))
        )
        results.append({
            "id": case["id"],
            "route": {
                "intent": chat_answer.trace.intent,
                "required_evidence": list(chat_answer.trace.capability_names),
                "needs_clarification": chat_answer.trace.intent == "clarification",
            },
            "retrieval": {"sources": [], "scores": [], "embedding_tokens": 0},
            "answer": {
                "text": answer_text,
                "answer_mode": answer_mode,
                "latency_ms": round(latency_ms, 1),
                "tokens": completion.to_dict(),
                "evaluation": evaluation,
            },
            "workflow": {
                "intent": chat_answer.trace.intent,
                "capability_names": list(chat_answer.trace.capability_names),
                "fact_ids": list(chat_answer.trace.fact_ids),
                "fallback_reason": chat_answer.trace.fallback_reason,
                "plan_valid": plan_valid,
                "required_arguments_bound": required_arguments_bound,
                "capability_output_valid": output_valid,
                "grounding_passed": grounding_passed,
                "relation_grounding_passed": relation_grounding_passed,
                "prompt_tokens": chat_answer.trace.prompt_tokens,
                "completion_tokens": chat_answer.trace.completion_tokens,
            },
        })
    return {
        "configuration": {
            "embedding_model": None,
            "chat_model": model,
            "model_policy": "simulation-structured",
            "top_k": None,
            "with_answers": True,
            "analysis_fixture": "fixed-simulation-v1",
        },
        "summary": {
            "case_count": len(results),
            "answer_metrics": summarize_answer_runs(results, dict(pricing) if pricing else None),
        },
        "results": results,
    }


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="固定Simulationケースを実行しMLflowへ記録します。")
    parser.add_argument("--cases", type=Path, default=DEFAULT_CASES)
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--tracking-uri", default=os.environ.get("MLFLOW_TRACKING_URI") or default_tracking_uri())
    parser.add_argument("--experiment-name", default=os.environ.get("MLFLOW_EXPERIMENT_NAME", DEFAULT_EXPERIMENT))
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_REPORT_DIR)
    parser.add_argument("--pricing-config", type=Path)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    with use_session(session_state_store.create_session()):
        if hasattr(sys.stdout, "reconfigure"):
            sys.stdout.reconfigure(encoding="utf-8")
        args = build_parser().parse_args(argv)
        load_dotenv(HERE.parents[1] / ".env")
        api_key = os.environ.get("OPENAI_API_KEY", "")
        if not api_key:
            raise SystemExit("環境変数 OPENAI_API_KEY を設定してください。")
        pricing = None
        if args.pricing_config:
            by_model = json.loads(args.pricing_config.read_text(encoding="utf-8"))
            if not isinstance(by_model, Mapping):
                raise ValueError("pricing config must be a JSON object keyed by model")
            pricing = by_model.get(args.model)
            if pricing is not None and not isinstance(pricing, Mapping):
                raise ValueError("model pricing must be a JSON object")
        cases = load_simulation_cases(args.cases)
        report = run_evaluation(cases, api_key=api_key, model=args.model, pricing=pricing)
        args.output_dir.mkdir(parents=True, exist_ok=True)
        report_path = args.output_dir / "simulation-structured.json"
        report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
        dataset = prepare_mlflow_dataset(
            cases,
            report,
            variant="simulation-structured",
            pricing=pricing,
            dataset_name="backend/evals/chatbot/simulation_cases.json",
        )
        recorded = record_report_with_mlflow(
            dataset=dataset,
            report=report,
            tracking_uri=args.tracking_uri,
            experiment_name=args.experiment_name,
            run_name="simulation-structured",
        )
        print(json.dumps(recorded, ensure_ascii=False, indent=2))
        return 0


if __name__ == "__main__":
    raise SystemExit(main())
