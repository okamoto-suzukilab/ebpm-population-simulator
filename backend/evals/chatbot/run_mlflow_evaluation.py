"""Record an existing chatbot evaluation report with MLflow GenAI Evaluation."""

from __future__ import annotations

import argparse
import json
import os
import sys
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from evals.chatbot.evaluation_contract import EvaluationDataset, prepare_mlflow_dataset
from evals.chatbot.mlflow_scorers import build_code_scorers
from evals.chatbot.run_baseline import DEFAULT_CASES, DEFAULT_OUTPUT, load_cases


HERE = Path(__file__).resolve().parent
DEFAULT_EXPERIMENT = "pca-app-chatbot-offline-evaluation"
DEFAULT_STORE = HERE / "reports" / "mlflow.db"
DEFAULT_ARTIFACTS = HERE / "reports" / "mlflow-artifacts"


def default_tracking_uri() -> str:
    return f"sqlite:///{DEFAULT_STORE.resolve()}"


def _load_json(path: Path) -> dict[str, Any]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise ValueError(f"JSON object required: {path}")
    return payload


def _flatten_metrics(prefix: str, value: object) -> dict[str, float]:
    metrics: dict[str, float] = {}
    if isinstance(value, Mapping):
        for key, item in value.items():
            child = f"{prefix}.{key}" if prefix else str(key)
            metrics.update(_flatten_metrics(child, item))
    elif isinstance(value, (int, float)) and not isinstance(value, bool):
        metrics[prefix] = float(value)
    return metrics


def _experiment_id(
    mlflow: Any,
    *,
    tracking_uri: str,
    experiment_name: str,
    artifact_location: Path,
) -> str:
    client = mlflow.MlflowClient(tracking_uri=tracking_uri)
    existing = client.get_experiment_by_name(experiment_name)
    if existing is not None:
        return existing.experiment_id
    location = None
    if tracking_uri.startswith("sqlite:///"):
        artifact_location.mkdir(parents=True, exist_ok=True)
        location = artifact_location.resolve().as_uri()
    return client.create_experiment(experiment_name, artifact_location=location)


def record_report_with_mlflow(
    *,
    dataset: EvaluationDataset,
    report: Mapping[str, Any],
    tracking_uri: str,
    experiment_name: str = DEFAULT_EXPERIMENT,
    run_name: str | None = None,
    artifact_location: Path = DEFAULT_ARTIFACTS,
    scorers: Sequence[Any] | None = None,
) -> dict[str, Any]:
    """Run code scorers on static outputs and persist one comparable MLflow run."""

    try:
        import mlflow
    except ImportError as exc:  # pragma: no cover - exercised in base-only environments
        raise RuntimeError("MLflow評価依存を requirements-eval.txt から導入してください。") from exc

    if not tracking_uri:
        raise ValueError("tracking_uri must not be empty")
    mlflow.set_tracking_uri(tracking_uri)
    experiment_id = _experiment_id(
        mlflow,
        tracking_uri=tracking_uri,
        experiment_name=experiment_name,
        artifact_location=artifact_location,
    )
    configuration = report.get("configuration")
    configuration = configuration if isinstance(configuration, Mapping) else {}
    summary = report.get("summary")
    summary = summary if isinstance(summary, Mapping) else {}

    with mlflow.start_run(
        experiment_id=experiment_id,
        run_name=run_name or f"{dataset.variant}-offline-evaluation",
    ) as active_run:
        mlflow.set_tags(
            {
                "evaluation.kind": "offline",
                "evaluation.variant": dataset.variant,
                "evaluation.dataset": dataset.dataset_name,
                "evaluation.scorer_type": "code_based",
                "llm_judge.enabled": "false",
                "product_runtime.dependency": "false",
            }
        )
        params = {
            "variant": dataset.variant,
            "case_count": dataset.case_count,
            "embedding_model": configuration.get("embedding_model") or "unknown",
            "chat_model": configuration.get("chat_model") or "unknown",
            "model_policy": configuration.get("model_policy") or "unknown",
            "top_k": configuration.get("top_k") or "unknown",
        }
        mlflow.log_params(params)
        summary_metrics = _flatten_metrics("runner", summary)
        if summary_metrics:
            mlflow.log_metrics(summary_metrics)
        mlflow.log_dict(
            {
                "variant": dataset.variant,
                "case_count": dataset.case_count,
                "dataset": dataset.dataset_name,
                "configuration": dict(configuration),
                "summary": dict(summary),
            },
            "evaluation/runner-summary.json",
        )
        evaluation = mlflow.genai.evaluate(
            data=list(dataset.rows),
            scorers=list(scorers) if scorers is not None else build_code_scorers(),
        )
        run_id = active_run.info.run_id

    return {
        "run_id": run_id,
        "experiment_id": experiment_id,
        "variant": dataset.variant,
        "case_count": dataset.case_count,
        "tracking_uri": tracking_uri,
        "metrics": {
            key: float(value)
            for key, value in evaluation.metrics.items()
            if isinstance(value, (int, float))
        },
    }


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="既存チャット評価reportをMLflow GenAI Evaluationへ記録します。"
    )
    parser.add_argument("--cases", type=Path, default=DEFAULT_CASES)
    parser.add_argument("--report", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--variant", required=True, help="例: baseline / langgraph")
    parser.add_argument(
        "--tracking-uri",
        default=os.environ.get("MLFLOW_TRACKING_URI") or default_tracking_uri(),
    )
    parser.add_argument(
        "--experiment-name",
        default=os.environ.get("MLFLOW_EXPERIMENT_NAME", DEFAULT_EXPERIMENT),
    )
    parser.add_argument("--run-name")
    parser.add_argument("--pricing-config", type=Path)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    args = build_parser().parse_args(argv)
    report = _load_json(args.report)
    pricing = _load_json(args.pricing_config) if args.pricing_config else None
    configuration = report.get("configuration")
    model = configuration.get("chat_model") if isinstance(configuration, Mapping) else None
    model_pricing = pricing.get(model) if pricing and isinstance(model, str) else None
    dataset = prepare_mlflow_dataset(
        load_cases(args.cases),
        report,
        variant=args.variant,
        pricing=model_pricing,
    )
    result = record_report_with_mlflow(
        dataset=dataset,
        report=report,
        tracking_uri=args.tracking_uri,
        experiment_name=args.experiment_name,
        run_name=args.run_name,
    )
    print(json.dumps(result, ensure_ascii=False, indent=2))
    if args.tracking_uri.startswith("sqlite:///"):
        print("MLflow UI起動:")
        print(
            "  mlflow server --host 127.0.0.1 --port 5000 "
            f"--backend-store-uri {args.tracking_uri}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
