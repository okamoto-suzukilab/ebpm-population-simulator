"""Run fixed TwoDMap cases and record contract metrics in MLflow."""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import pandas as pd
from dotenv import load_dotenv

from app.services.analysis_session import session_state_store, use_session
from app.services.chatbot.context import AnalysisSnapshot, context_version_for_snapshot
from app.services.chatbot.planner.capabilities import DEFAULT_CAPABILITY_REGISTRY
from app.services.chatbot.planner.question_planner import QuestionPlanningResult
from app.services.chatbot.planner.twodmap_question_planner import plan_twodmap_question
from app.services.chatbot.planner.validation import PlanValidationResult, validate_operation_plan
from app.services.chatbot.router import route_intent
from app.services.chatbot.twodmap_structured_chat import generate_twodmap_structured_answer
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
DEFAULT_CASES = HERE / "twodmap_cases.json"
DEFAULT_REPORT_DIR = HERE / "reports"
EXECUTION_FAILURE_CAVEATS = {
    "invalid_plan",
    "unknown_capability",
    "missing_handler",
    "missing_required_arguments",
    "capability_failed",
    "invalid_capability_output",
    "invalid_output_fields",
}
ANSWER_FAILURE_CAVEATS = {
    *EXECUTION_FAILURE_CAVEATS,
    "execution_target_mismatch",
    "invalid_structured_answer",
    "plan_validation_failed",
    "stale_context",
    "ungrounded_answer",
}


def fixed_twodmap_snapshot() -> AnalysisSnapshot:
    return AnalysisSnapshot(
        dataframe=None,
        cause_dataframe=pd.DataFrame({
            "市町村": ["水戸市", "日立市"],
            "住宅": [20.0, 10.0],
            "所得": [5.0, 15.0],
        }),
        pca_result={"columns": ["住宅", "所得"], "components": [[0.8, -0.2]]},
        pca_components_count=1,
        pca_labels={"PC1": "住環境"},
        impact_result={
            "n_components": 1,
            "targets": {},
            "derived_contributions": {
                "人口増減率": {"labels": ["住宅", "所得"], "values": [0.3, 0.2]},
            },
            "pc_labels": {"PC1": "住環境"},
        },
    )


def load_twodmap_cases(path: Path = DEFAULT_CASES) -> list[dict[str, Any]]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, list) or not all(isinstance(item, dict) for item in payload):
        raise ValueError("TwoDMap evaluation cases must be a JSON list of objects")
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


def run_evaluation(
    cases: Sequence[Mapping[str, Any]],
    *,
    api_key: str,
    model: str,
    pricing: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    snapshot = fixed_twodmap_snapshot()
    version = context_version_for_snapshot(snapshot)
    results: list[dict[str, Any]] = []
    for case in cases:
        completion = MeasuredCompletion(api_key)
        captured: dict[str, QuestionPlanningResult] = {}

        def planner(**kwargs: Any) -> QuestionPlanningResult:
            result = plan_twodmap_question(**kwargs)
            captured["planning"] = result
            return result

        context = case.get("ui_context")
        context = context if isinstance(context, Mapping) else {}
        started = time.perf_counter()
        response = generate_twodmap_structured_answer(
            api_key=api_key,
            message=str(case["question"]),
            current_region=context.get("region"),
            current_target=context.get("target"),
            history=tuple(case.get("history", [])),
            model=model,
            planner=planner,
            completion=completion,
            snapshotter=lambda: snapshot,
            current_version=lambda: version,
        )
        latency_ms = (time.perf_counter() - started) * 1000
        planning = captured.get("planning")
        validation = validate_operation_plan(planning.plan) if planning else None
        answer_text = response.get("answer") if isinstance(response.get("answer"), str) else ""
        evaluation = evaluate_answer(answer_text, [], dict(case))
        route = route_intent(str(case["question"]), context.get("screen"))
        caveats = response.get("caveats")
        output_valid = not bool(
            set(caveats) & ANSWER_FAILURE_CAVEATS if isinstance(caveats, list) else False
        )
        answer_mode = response.get("answer_mode")
        citations = response.get("citations")
        grounding_passed = (
            response.get("omitted_claim_count", 0) == 0
            and output_valid
            and (
                answer_mode != "twodmap_structured"
                or bool(citations)
            )
        )
        results.append({
            "id": case["id"],
            "route": {
                "intent": route.intent,
                "required_evidence": list(route.required_evidence),
                "needs_clarification": route.needs_clarification,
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
                "capability_names": list(planning.capability_names) if planning else [],
                "plan_valid": validation.valid if validation else None,
                "required_arguments_bound": _arguments_are_bound(validation),
                "capability_output_valid": output_valid,
                "grounding_passed": grounding_passed,
            },
        })
    return {
        "configuration": {
            "embedding_model": None,
            "chat_model": model,
            "model_policy": "twodmap-structured",
            "top_k": None,
            "with_answers": True,
            "analysis_fixture": "fixed-twodmap-v1",
        },
        "summary": {
            "case_count": len(results),
            "answer_metrics": summarize_answer_runs(results, dict(pricing) if pricing else None),
        },
        "results": results,
    }


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="固定TwoDMapケースを実行しMLflowへ記録します。")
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
        cases = load_twodmap_cases(args.cases)
        report = run_evaluation(cases, api_key=api_key, model=args.model, pricing=pricing)
        args.output_dir.mkdir(parents=True, exist_ok=True)
        report_path = args.output_dir / "twodmap-structured.json"
        report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
        dataset = prepare_mlflow_dataset(
            cases,
            report,
            variant="twodmap-structured",
            pricing=pricing,
            dataset_name="backend/evals/chatbot/twodmap_cases.json",
        )
        recorded = record_report_with_mlflow(
            dataset=dataset,
            report=report,
            tracking_uri=args.tracking_uri,
            experiment_name=args.experiment_name,
            run_name="twodmap-structured",
        )
        print(json.dumps(recorded, ensure_ascii=False, indent=2))
        return 0


if __name__ == "__main__":
    raise SystemExit(main())
