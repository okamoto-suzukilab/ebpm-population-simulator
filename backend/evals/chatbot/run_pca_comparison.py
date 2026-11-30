"""Run the same fixed PCA cases through baseline and LangGraph, then log both."""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from openai import OpenAI
from dotenv import load_dotenv

from app.services.analysis_session import session_state_store, use_session
from app.services.chatbot.context import AnalysisSnapshot, context_version_for_snapshot
from app.services.chatbot.pca_structured_chat import generate_pca_structured_answer
from app.services.chatbot.pca_workflow import run_pca_workflow
from app.services.chatbot.planner.capabilities import DEFAULT_CAPABILITY_REGISTRY
from app.services.chatbot.planner.question_planner import (
    QuestionPlanningResult,
    plan_pca_question,
)
from app.services.chatbot.planner.validation import PlanValidationResult, validate_operation_plan
from app.services.chatbot.router import route_intent
from app.services.llm.model_policy import DEFAULT_MODEL
from app.services.llm.prompt_registry import PromptContract
from evals.chatbot.evaluation_contract import prepare_mlflow_dataset
from evals.chatbot.metrics import evaluate_answer, summarize_answer_runs
from evals.chatbot.run_mlflow_evaluation import (
    DEFAULT_EXPERIMENT,
    default_tracking_uri,
    record_report_with_mlflow,
)


HERE = Path(__file__).resolve().parent
DEFAULT_PCA_CASES = HERE / "pca_cases.json"
DEFAULT_REPORT_DIR = HERE / "reports"
EXECUTION_FAILURE_CAVEATS = {
    "invalid_plan",
    "unknown_capability",
    "missing_handler",
    "missing_required_arguments",
    "capability_failed",
    "invalid_capability_output",
    "invalid_output_fields",
    "invalid_pca_result",
}


class MeasuredCompletion:
    """Evaluation-only OpenAI boundary that keeps aggregate usage, never the key."""

    def __init__(self, api_key: str) -> None:
        self._client = OpenAI(api_key=api_key)
        self.prompt_tokens = 0
        self.completion_tokens = 0
        self.total_tokens = 0

    def __call__(
        self,
        *,
        api_key: str,
        model: str,
        prompt: PromptContract,
        user_prompt: str,
    ) -> str:
        del api_key
        request: dict[str, Any] = {
            "model": model,
            "messages": [
                {"role": "system", "content": prompt.system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            "max_tokens": prompt.max_tokens,
            "temperature": prompt.temperature,
        }
        if prompt.response_format is not None:
            request["response_format"] = prompt.response_format
        response = self._client.chat.completions.create(**request)
        usage = response.usage
        self.prompt_tokens += getattr(usage, "prompt_tokens", 0) or 0
        self.completion_tokens += getattr(usage, "completion_tokens", 0) or 0
        self.total_tokens += getattr(usage, "total_tokens", 0) or 0
        content = response.choices[0].message.content
        if not isinstance(content, str) or not content.strip():
            raise ValueError("評価対象のLLM回答が空です。")
        return content.strip()

    def to_dict(self) -> dict[str, int]:
        return {
            "prompt": self.prompt_tokens,
            "completion": self.completion_tokens,
            "total": self.total_tokens,
        }


def fixed_pca_snapshot() -> AnalysisSnapshot:
    """Small deterministic analysis fixture shared by both variants."""

    return AnalysisSnapshot(
        dataframe=None,
        cause_dataframe=None,
        pca_result={
            "regions": ["水戸市", "つくば市", "日立市"],
            "columns": ["人口", "住宅", "所得"],
            "scores": [[2.0, -1.0], [0.0, 0.0], [-2.0, 1.0]],
            "components": [[0.5, -0.2, 0.3], [-0.1, 0.7, 0.2]],
            "explained_variance_ratio": [0.6, 0.3],
            "cumulative_explained_variance": [0.6, 0.9],
            "n_samples": 3,
            "n_features": 3,
        },
        pca_components_count=2,
        pca_labels={"PC1": "都市性", "PC2": "住宅性"},
        impact_result=None,
    )


def load_pca_cases(path: Path = DEFAULT_PCA_CASES) -> list[dict[str, Any]]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, list) or not all(isinstance(item, dict) for item in payload):
        raise ValueError("PCA evaluation cases must be a JSON list of objects")
    return payload


def _arguments_are_bound(validation: PlanValidationResult | None) -> bool | None:
    if validation is None:
        return None
    if not validation.valid:
        return False
    for invocation in validation.invocations:
        capability = DEFAULT_CAPABILITY_REGISTRY.get(invocation.capability_name)
        if capability is None:
            return False
        if any(name not in invocation.arguments for name in capability.required_arguments):
            return False
    return True


def _grounding_passed(response: Mapping[str, Any]) -> bool:
    rejected = response.get("omitted_claim_count")
    caveats = response.get("caveats")
    invalid_codes = {
        "invalid_structured_answer",
        "ungrounded_answer",
        "execution_target_mismatch",
        "plan_validation_failed",
        *EXECUTION_FAILURE_CAVEATS,
    }
    return (
        (not isinstance(rejected, int) or rejected == 0)
        and not (set(caveats) & invalid_codes if isinstance(caveats, list) else False)
    )


def _capability_output_valid(
    response: Mapping[str, Any],
    planning: QuestionPlanningResult | None,
) -> bool | None:
    if planning is None:
        return None
    caveats = response.get("caveats")
    if not isinstance(caveats, list):
        return True
    return not bool(set(caveats) & EXECUTION_FAILURE_CAVEATS)


def _result_item(
    *,
    case: Mapping[str, Any],
    response: Mapping[str, Any],
    planning: QuestionPlanningResult | None,
    validation: PlanValidationResult | None,
    completion: MeasuredCompletion,
    latency_ms: float,
    capability_output_valid: bool | None,
) -> dict[str, Any]:
    ui_context = case.get("ui_context")
    ui_context = ui_context if isinstance(ui_context, Mapping) else {}
    route = route_intent(case["question"], ui_context.get("screen"))
    answer_text = response.get("answer", "")
    answer_evaluation = evaluate_answer(
        answer_text if isinstance(answer_text, str) else "",
        [],
        dict(case),
    )
    return {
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
            "evaluation": answer_evaluation,
        },
        "workflow": {
            "capability_names": list(planning.capability_names) if planning else [],
            "plan_valid": validation.valid if validation else None,
            "required_arguments_bound": _arguments_are_bound(validation),
            "capability_output_valid": capability_output_valid,
            "grounding_passed": _grounding_passed(response),
        },
    }


def run_variant(
    cases: Sequence[Mapping[str, Any]],
    *,
    variant: str,
    api_key: str,
    model: str,
    pricing: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    if variant not in {"baseline", "langgraph"}:
        raise ValueError("variant must be baseline or langgraph")
    snapshot = fixed_pca_snapshot()
    context_version = context_version_for_snapshot(snapshot)
    results: list[dict[str, Any]] = []
    for case in cases:
        completion = MeasuredCompletion(api_key)
        captured: dict[str, QuestionPlanningResult] = {}

        def planner(**kwargs: Any) -> QuestionPlanningResult:
            kwargs["completion"] = completion
            result = plan_pca_question(**kwargs)
            captured["planning"] = result
            return result

        ui_context = case.get("ui_context")
        ui_context = ui_context if isinstance(ui_context, Mapping) else {}
        started = time.perf_counter()
        capability_output_valid: bool | None = None
        if variant == "baseline":
            response = generate_pca_structured_answer(
                api_key=api_key,
                message=case["question"],
                current_region=ui_context.get("region"),
                history=tuple(case.get("history", [])),
                model=model,
                planner=planner,
                completion=completion,
                snapshotter=lambda: snapshot,
                current_version=lambda: context_version,
            )
            capability_output_valid = _capability_output_valid(
                response,
                captured.get("planning"),
            )
        else:
            state = run_pca_workflow(
                api_key=api_key,
                message=case["question"],
                current_region=ui_context.get("region"),
                history=tuple(case.get("history", [])),
                model=model,
                planner=planner,
                completion=completion,
                snapshotter=lambda: snapshot,
                current_version=lambda: context_version,
            )
            response = state["response"]
            capability_output_valid = True if state.get("execution") is not None else None
        latency_ms = (time.perf_counter() - started) * 1000
        planning = captured.get("planning")
        validation = validate_operation_plan(planning.plan) if planning else None
        results.append(
            _result_item(
                case=case,
                response=response,
                planning=planning,
                validation=validation,
                completion=completion,
                latency_ms=latency_ms,
                capability_output_valid=capability_output_valid,
            )
        )

    summary = {
        "case_count": len(results),
        "answer_metrics": summarize_answer_runs(results, dict(pricing) if pricing else None),
    }
    return {
        "configuration": {
            "embedding_model": None,
            "chat_model": model,
            "model_policy": "pca-comparison",
            "top_k": None,
            "with_answers": True,
            "analysis_fixture": "fixed-pca-v1",
        },
        "summary": summary,
        "results": results,
    }


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="固定PCAケースをbaselineとLangGraphで実行し、MLflowへ比較記録します。"
    )
    parser.add_argument("--cases", type=Path, default=DEFAULT_PCA_CASES)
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
    parser.add_argument(
        "--pricing-config",
        type=Path,
        help="モデル別単価JSON。未指定なら費用はN/Aとして記録します。",
    )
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
        cases = load_pca_cases(args.cases)
        pricing = None
        if args.pricing_config:
            pricing_by_model = json.loads(args.pricing_config.read_text(encoding="utf-8"))
            if not isinstance(pricing_by_model, Mapping):
                raise ValueError("pricing config must be a JSON object keyed by model")
            pricing = pricing_by_model.get(args.model)
            if pricing is not None and not isinstance(pricing, Mapping):
                raise ValueError("model pricing must be a JSON object")
        args.output_dir.mkdir(parents=True, exist_ok=True)
        recorded: list[dict[str, Any]] = []
        for variant in ("baseline", "langgraph"):
            report = run_variant(
                cases,
                variant=variant,
                api_key=api_key,
                model=args.model,
                pricing=pricing,
            )
            report_path = args.output_dir / f"pca-{variant}.json"
            report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
            dataset = prepare_mlflow_dataset(
                cases,
                report,
                variant=variant,
                pricing=pricing,
                dataset_name="backend/evals/chatbot/pca_cases.json",
            )
            recorded.append(
                record_report_with_mlflow(
                    dataset=dataset,
                    report=report,
                    tracking_uri=args.tracking_uri,
                    experiment_name=args.experiment_name,
                    run_name=f"pca-{variant}",
                )
            )
        print(json.dumps(recorded, ensure_ascii=False, indent=2))
        print("MLflow UI起動:")
        print(
            "  mlflow server --host 127.0.0.1 --port 5000 "
            f"--backend-store-uri {args.tracking_uri}"
        )
        return 0


if __name__ == "__main__":
    raise SystemExit(main())
