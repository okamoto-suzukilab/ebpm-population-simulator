"""Run fixed Impact cases and record deterministic contract metrics in MLflow."""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from dotenv import load_dotenv

from app.services.analysis_session import session_state_store, use_session
from app.services.chatbot.context import AnalysisSnapshot, context_version_for_snapshot
from app.services.chatbot.impact_structured_chat import generate_impact_structured_answer
from app.services.chatbot.planner.capabilities import DEFAULT_CAPABILITY_REGISTRY
from app.services.chatbot.planner.impact_question_planner import plan_impact_question
from app.services.chatbot.planner.question_planner import QuestionPlanningResult
from app.services.chatbot.planner.validation import PlanValidationResult, validate_operation_plan
from app.services.chatbot.router import route_intent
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
DEFAULT_IMPACT_CASES = HERE / "impact_cases.json"
DEFAULT_REPORT_DIR = HERE / "reports"
EXECUTION_FAILURE_CAVEATS = {
    "invalid_plan",
    "unknown_capability",
    "missing_handler",
    "missing_required_arguments",
    "capability_failed",
    "invalid_capability_output",
    "invalid_output_fields",
    "invalid_impact_result",
}


def fixed_impact_snapshot() -> AnalysisSnapshot:
    return AnalysisSnapshot(
        dataframe=None,
        cause_dataframe=None,
        pca_result=None,
        pca_components_count=2,
        pca_labels={},
        impact_result={
            "n_components": 2,
            "targets": {
                "転入率": {
                    "adj_r_squared": 0.64,
                    "contributions": {
                        "labels": ["住宅", "所得", "医療"],
                        "values": [-0.8, 0.5, 0.2],
                    },
                }
            },
            "derived_contributions": {
                "人口増減率": {
                    "labels": ["住宅", "所得"],
                    "values": [-1.2, 0.6],
                }
            },
        },
    )


def load_impact_cases(path: Path = DEFAULT_IMPACT_CASES) -> list[dict[str, Any]]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, list) or not all(isinstance(item, dict) for item in payload):
        raise ValueError("Impact evaluation cases must be a JSON list of objects")
    return payload


def _arguments_are_bound(validation: PlanValidationResult | None) -> bool | None:
    if validation is None:
        return None
    if not validation.valid:
        return False
    return all(
        capability is not None
        and all(name in invocation.arguments for name in capability.required_arguments)
        for invocation in validation.invocations
        for capability in (DEFAULT_CAPABILITY_REGISTRY.get(invocation.capability_name),)
    )


def _grounding_passed(response: Mapping[str, Any]) -> bool:
    rejected = response.get("omitted_claim_count")
    caveats = response.get("caveats")
    return (
        (not isinstance(rejected, int) or rejected == 0)
        and not (
            set(caveats) & EXECUTION_FAILURE_CAVEATS
            if isinstance(caveats, list)
            else False
        )
    )


def run_evaluation(
    cases: Sequence[Mapping[str, Any]],
    *,
    api_key: str,
    model: str,
    pricing: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    snapshot = fixed_impact_snapshot()
    context_version = context_version_for_snapshot(snapshot)
    results: list[dict[str, Any]] = []
    for case in cases:
        completion = MeasuredCompletion(api_key)
        captured: dict[str, QuestionPlanningResult] = {}

        def planner(**kwargs: Any) -> QuestionPlanningResult:
            kwargs["completion"] = completion
            result = plan_impact_question(**kwargs)
            captured["planning"] = result
            return result

        ui_context = case.get("ui_context")
        ui_context = ui_context if isinstance(ui_context, Mapping) else {}
        started = time.perf_counter()
        response = generate_impact_structured_answer(
            api_key=api_key,
            message=str(case["question"]),
            current_region=ui_context.get("region"),
            current_target=ui_context.get("target"),
            history=tuple(case.get("history", [])),
            model=model,
            planner=planner,
            completion=completion,
            snapshotter=lambda: snapshot,
            current_version=lambda: context_version,
        )
        latency_ms = (time.perf_counter() - started) * 1000
        planning = captured.get("planning")
        validation = validate_operation_plan(planning.plan) if planning else None
        answer_text = response.get("answer") if isinstance(response.get("answer"), str) else ""
        evaluation = evaluate_answer(answer_text, [], dict(case))
        route = route_intent(str(case["question"]), ui_context.get("screen"))
        caveats = response.get("caveats")
        output_valid = not bool(
            set(caveats) & EXECUTION_FAILURE_CAVEATS if isinstance(caveats, list) else False
        )
        results.append(
            {
                "id": case["id"],
                "route": {
                    "intent": route.intent,
                    "required_evidence": list(route.required_evidence),
                    "needs_clarification": route.needs_clarification,
                },
                "retrieval": {"sources": [], "scores": [], "embedding_tokens": 0},
                "answer": {
                    "text": answer_text,
                    "answer_mode": response.get("answer_mode"),
                    "latency_ms": round(latency_ms, 1),
                    "tokens": completion.to_dict(),
                    "evaluation": evaluation,
                },
                "workflow": {
                    "capability_names": list(planning.capability_names) if planning else [],
                    "plan_valid": validation.valid if validation else None,
                    "required_arguments_bound": _arguments_are_bound(validation),
                    "capability_output_valid": output_valid,
                    "grounding_passed": _grounding_passed(response),
                },
            }
        )
    return {
        "configuration": {
            "embedding_model": None,
            "chat_model": model,
            "model_policy": "impact-structured",
            "top_k": None,
            "with_answers": True,
            "analysis_fixture": "fixed-impact-v1",
        },
        "summary": {
            "case_count": len(results),
            "answer_metrics": summarize_answer_runs(results, dict(pricing) if pricing else None),
        },
        "results": results,
    }


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="固定Impactケースを実行し、MLflowへ契約指標を記録します。"
    )
    parser.add_argument("--cases", type=Path, default=DEFAULT_IMPACT_CASES)
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument(
        "--tracking-uri",
        default=os.environ.get("MLFLOW_TRACKING_URI") or default_tracking_uri(),
    )
    parser.add_argument(
        "--experiment-name",
        default=os.environ.get("MLFLOW_EXPERIMENT_NAME", DEFAULT_EXPERIMENT),
    )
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
            pricing_by_model = json.loads(args.pricing_config.read_text(encoding="utf-8"))
            if not isinstance(pricing_by_model, Mapping):
                raise ValueError("pricing config must be a JSON object keyed by model")
            pricing = pricing_by_model.get(args.model)
            if pricing is not None and not isinstance(pricing, Mapping):
                raise ValueError("model pricing must be a JSON object")
        cases = load_impact_cases(args.cases)
        report = run_evaluation(cases, api_key=api_key, model=args.model, pricing=pricing)
        args.output_dir.mkdir(parents=True, exist_ok=True)
        report_path = args.output_dir / "impact-structured.json"
        report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
        dataset = prepare_mlflow_dataset(
            cases,
            report,
            variant="impact-structured",
            pricing=pricing,
            dataset_name="backend/evals/chatbot/impact_cases.json",
        )
        recorded = record_report_with_mlflow(
            dataset=dataset,
            report=report,
            tracking_uri=args.tracking_uri,
            experiment_name=args.experiment_name,
            run_name="impact-structured",
        )
        print(json.dumps(recorded, ensure_ascii=False, indent=2))
        return 0


if __name__ == "__main__":
    raise SystemExit(main())
