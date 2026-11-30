from __future__ import annotations

import builtins
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import MagicMock, Mock, patch

from app.services.chatbot.context import AnalysisSnapshot, context_version_for_snapshot
from app.services.chatbot.pca_workflow import generate_pca_workflow_answer
from app.services.chatbot.workflow_observer import (
    MlflowWorkflowObserver,
    NoopWorkflowObserver,
    answer_workflow_observer_from_environment,
    safe_trace_value,
    tracing_configuration_allows_content,
    tracing_configuration_allows_metrics,
    workflow_observer_from_environment,
)


class WorkflowObserverPrivacyTest(unittest.TestCase):
    def test_metric_only_tracing_does_not_require_content_capture(self) -> None:
        values = {
            "LLMOPS_TRACING_ENABLED": "true",
            "MLFLOW_TRACKING_URI": "sqlite:///trace.db",
            "LLMOPS_ENVIRONMENT": "development",
        }

        self.assertTrue(tracing_configuration_allows_metrics(values))
        self.assertFalse(tracing_configuration_allows_content(values))

    def test_metric_only_observer_does_not_set_inputs_or_outputs(self) -> None:
        observer = MlflowWorkflowObserver(
            tracking_uri="sqlite:///unused.db",
            experiment_name="test",
            capture_content=False,
        )
        span = Mock()
        span_context = MagicMock()
        span_context.__enter__.return_value = span

        with (
            patch.object(observer, "_set_experiment"),
            patch("mlflow.start_span", return_value=span_context),
        ):
            result = observer.observe(
                "answer",
                span_type="WORKFLOW",
                inputs={"question": "保存しない質問"},
                attributes={"intent": "factual"},
                operation=Mock(return_value={"answer": "保存しない回答"}),
            )

        self.assertEqual(result["answer"], "保存しない回答")
        span.set_inputs.assert_not_called()
        span.set_outputs.assert_not_called()

    def test_observer_records_attributes_added_during_the_operation(self) -> None:
        observer = MlflowWorkflowObserver(
            tracking_uri="sqlite:///unused.db",
            experiment_name="test",
            capture_content=False,
        )
        span = Mock()
        span_context = MagicMock()
        span_context.__enter__.return_value = span
        attributes: dict[str, object] = {}

        def operation():
            attributes.update({"intent": "factual", "prompt_tokens": 12})
            return {"answer": "done"}

        with (
            patch.object(observer, "_set_experiment"),
            patch("mlflow.start_span", return_value=span_context) as start_span,
        ):
            observer.observe(
                "answer",
                span_type="WORKFLOW",
                inputs={},
                attributes=attributes,
                operation=operation,
            )

        self.assertEqual(start_span.call_args.kwargs["attributes"], {})
        span.set_attributes.assert_called_once_with({
            "intent": "factual",
            "prompt_tokens": 12,
        })
    def test_safe_trace_value_keeps_content_and_redacts_credentials(self) -> None:
        value = safe_trace_value(
            {
                "question": "PC1を説明して",
                "Authorization": "Bearer private-token-value",
                "OPENAI_API_KEY": "sk-1234567890abcdefghijkl",
                "tokens": {"input": 10, "output": 5},
                "nested": ["回答全文"],
            }
        )

        self.assertEqual(value["question"], "PC1を説明して")
        self.assertEqual(value["Authorization"], "[REDACTED]")
        self.assertEqual(value["OPENAI_API_KEY"], "[REDACTED]")
        self.assertEqual(value["tokens"], {"input": 10, "output": 5})
        self.assertNotIn("private-token-value", repr(value))
        self.assertNotIn("sk-1234567890abcdefghijkl", repr(value))

    def test_content_capture_requires_all_gates_and_production_approval(self) -> None:
        base = {
            "LLMOPS_TRACING_ENABLED": "true",
            "LLMOPS_CAPTURE_CONTENT": "true",
            "MLFLOW_TRACKING_URI": "sqlite:///trace.db",
            "LLMOPS_ENVIRONMENT": "development",
        }
        self.assertTrue(tracing_configuration_allows_content(base))
        for missing in (
            "LLMOPS_TRACING_ENABLED",
            "LLMOPS_CAPTURE_CONTENT",
            "MLFLOW_TRACKING_URI",
        ):
            with self.subTest(missing=missing):
                values = dict(base)
                values.pop(missing)
                self.assertFalse(tracing_configuration_allows_content(values))

        production = {**base, "LLMOPS_ENVIRONMENT": "production"}
        self.assertFalse(tracing_configuration_allows_content(production))
        production["LLMOPS_PRODUCTION_CAPTURE_APPROVAL"] = "release-approved-2026-08"
        self.assertTrue(tracing_configuration_allows_content(production))

        demo = {**base, "LLMOPS_ENVIRONMENT": "demo"}
        self.assertTrue(tracing_configuration_allows_metrics(demo))
        self.assertFalse(tracing_configuration_allows_content(demo))
        demo["LLMOPS_PRODUCTION_CAPTURE_APPROVAL"] = "release-approved-2026-08"
        self.assertFalse(tracing_configuration_allows_content(demo))

    def test_disabled_configuration_does_not_import_or_require_mlflow(self) -> None:
        original_import = builtins.__import__

        def reject_mlflow(name, *args, **kwargs):
            if name == "mlflow" or name.startswith("mlflow."):
                raise AssertionError("disabled tracing must not import MLflow")
            return original_import(name, *args, **kwargs)

        with patch("builtins.__import__", side_effect=reject_mlflow):
            observer = workflow_observer_from_environment({})

        self.assertIsInstance(observer, NoopWorkflowObserver)
        operation = Mock(return_value={"answer": "unchanged"})
        self.assertEqual(
            observer.observe(
                "workflow",
                span_type="WORKFLOW",
                inputs={"question": "test"},
                operation=operation,
            ),
            {"answer": "unchanged"},
        )
        operation.assert_called_once()

    def test_existing_workflow_observer_still_requires_content_capture(self) -> None:
        environment = {
            "LLMOPS_TRACING_ENABLED": "true",
            "MLFLOW_TRACKING_URI": "sqlite:///trace.db",
            "LLMOPS_ENVIRONMENT": "development",
        }

        self.assertIsInstance(
            workflow_observer_from_environment(environment),
            NoopWorkflowObserver,
        )
        self.assertIsInstance(
            answer_workflow_observer_from_environment(environment),
            MlflowWorkflowObserver,
        )

    def test_mlflow_start_failure_runs_operation_once_and_returns_unchanged(self) -> None:
        observer = MlflowWorkflowObserver(
            tracking_uri="http://127.0.0.1:1",
            experiment_name="unavailable",
        )
        operation = Mock(return_value={"answer": "safe"})

        with patch.object(
            observer,
            "_set_experiment",
            side_effect=RuntimeError("offline"),
        ):
            result = observer.observe(
                "workflow",
                span_type="WORKFLOW",
                inputs={"question": "test"},
                operation=operation,
            )

        self.assertEqual(result, {"answer": "safe"})
        operation.assert_called_once()

    def test_provider_exception_is_re_raised_but_credential_is_redacted_from_span(self) -> None:
        observer = MlflowWorkflowObserver(
            tracking_uri="sqlite:///unused.db",
            experiment_name="test",
        )
        span = Mock()
        span_context = MagicMock()
        span_context.__enter__.return_value = span
        span_context.__exit__.return_value = False
        provider_error = ValueError("Bearer private-provider-credential")

        with (
            patch.object(observer, "_set_experiment"),
            patch("mlflow.start_span", return_value=span_context),
            self.assertRaises(ValueError) as raised,
        ):
            observer.observe(
                "model",
                span_type="CHAT_MODEL",
                inputs={"question": "test"},
                operation=Mock(side_effect=provider_error),
            )

        self.assertIs(raised.exception, provider_error)
        recorded = str(span.record_exception.call_args.args[0])
        self.assertIn("[REDACTED]", recorded)
        self.assertNotIn("private-provider-credential", recorded)
        span_context.__exit__.assert_called_once_with(None, None, None)

    def test_metric_only_exception_does_not_record_submitted_text(self) -> None:
        observer = MlflowWorkflowObserver(
            tracking_uri="sqlite:///unused.db", experiment_name="test", capture_content=False,
        )
        span = Mock()
        span_context = MagicMock()
        span_context.__enter__.return_value = span
        submitted_text = "利用者の質問本文"

        with (
            patch.object(observer, "_set_experiment"),
            patch("mlflow.start_span", return_value=span_context),
            self.assertRaisesRegex(ValueError, submitted_text),
        ):
            observer.observe(
                "model", span_type="CHAT_MODEL", inputs={"question": submitted_text},
                operation=Mock(side_effect=ValueError(submitted_text)),
            )

        recorded = str(span.record_exception.call_args.args[0])
        self.assertEqual(recorded, "ValueError")
        span.set_inputs.assert_not_called()
        span.set_outputs.assert_not_called()


class MlflowWorkflowTracingIntegrationTest(unittest.TestCase):
    def test_metric_only_trace_keeps_attributes_without_question_or_answer(self) -> None:
        try:
            import mlflow
        except ImportError:
            self.skipTest("requirements-eval.txt is not installed")

        with tempfile.TemporaryDirectory(prefix="answer-metric-trace-") as directory:
            tracking_uri = f"sqlite:///{Path(directory) / 'trace.db'}"
            environment = {
                "LLMOPS_TRACING_ENABLED": "true",
                "LLMOPS_ENVIRONMENT": "test",
                "LLMOPS_EXPERIMENT_NAME": "answer-metric-only-contract",
                "MLFLOW_TRACKING_URI": tracking_uri,
            }
            observer = answer_workflow_observer_from_environment(environment)

            result = observer.observe(
                "chatbot_answer",
                span_type="WORKFLOW",
                inputs={"question": "保存してはいけない質問"},
                attributes={"intent": "factual", "prompt_tokens": 12},
                operation=lambda: {"answer": "保存してはいけない回答"},
            )

            self.assertEqual(result["answer"], "保存してはいけない回答")
            mlflow.flush_trace_async_logging()
            client = mlflow.MlflowClient(tracking_uri=tracking_uri)
            experiment = client.get_experiment_by_name("answer-metric-only-contract")
            self.assertIsNotNone(experiment)
            traces = client.search_traces(
                experiment_ids=[experiment.experiment_id], include_spans=True, flush=True
            )
            trace_text = repr(traces[0].to_dict())
            self.assertIn("factual", trace_text)
            self.assertIn("prompt_tokens", trace_text)
            self.assertNotIn("保存してはいけない質問", trace_text)
            self.assertNotIn("保存してはいけない回答", trace_text)

    def test_opt_in_trace_contains_full_content_and_node_transition_without_key(self) -> None:
        try:
            import mlflow
        except ImportError:
            self.skipTest("requirements-eval.txt is not installed")

        with tempfile.TemporaryDirectory(prefix="pca-workflow-trace-") as directory:
            root = Path(directory)
            tracking_uri = f"sqlite:///{root / 'trace.db'}"
            environment = {
                "LLMOPS_TRACING_ENABLED": "true",
                "LLMOPS_CAPTURE_CONTENT": "true",
                "LLMOPS_ENVIRONMENT": "test",
                "LLMOPS_EXPERIMENT_NAME": "workflow-trace-contract",
                "MLFLOW_TRACKING_URI": tracking_uri,
            }
            with patch.dict("os.environ", environment, clear=False):
                snapshot = AnalysisSnapshot(
                    dataframe=None,
                    cause_dataframe=None,
                    pca_result={
                        "regions": ["水戸市", "つくば市", "日立市"],
                        "columns": ["人口", "住宅", "所得"],
                        "scores": [[2.0], [0.0], [-2.0]],
                        "components": [[0.5, -0.2, 0.3]],
                        "explained_variance_ratio": [0.8],
                        "cumulative_explained_variance": [0.8],
                        "n_samples": 3,
                        "n_features": 3,
                    },
                    pca_components_count=1,
                    pca_labels={"PC1": "都市性"},
                    impact_result=None,
                )

                def completion(**kwargs) -> str:
                    if kwargs["prompt"].name == "chatbot.goal_planner.v1":
                        return json.dumps(
                            {
                                "strategy": "factual",
                                "subject_ids": ["component:1"],
                                "evidence_roles": ["top_features"],
                            }
                        )
                    request = json.loads(kwargs["user_prompt"])
                    fact = next(
                        item
                        for item in request["facts"]["facts"]
                        if item["capability_name"] == "get_pca_top_features"
                    )
                    return json.dumps(
                        {
                            "context_version": request["facts"]["context_version"],
                            "claims": [
                                {
                                    "text": "PC1の混合比率の最上位は人口です。",
                                    "fact_ids": [fact["fact_id"]],
                                }
                            ],
                            "suggested_questions": ["PC1の寄与率は？"],
                        },
                        ensure_ascii=False,
                    )

                response = generate_pca_workflow_answer(
                    api_key="sk-secret-that-must-never-be-traced",
                    message="PC1の上位項目を教えてください。",
                    history=(
                        {"role": "user", "content": "この会話履歴も保存して"},
                    ),
                    snapshotter=lambda: snapshot,
                    current_version=lambda: context_version_for_snapshot(snapshot),
                    completion=completion,
                )

            mlflow.flush_trace_async_logging()
            client = mlflow.MlflowClient(tracking_uri=tracking_uri)
            experiment = client.get_experiment_by_name("workflow-trace-contract")
            self.assertIsNotNone(experiment)
            traces = client.search_traces(
                experiment_ids=[experiment.experiment_id],
                include_spans=True,
                flush=True,
            )
            self.assertEqual(len(traces), 1)
            trace_text = repr(traces[0].to_dict())
            self.assertIn("PC1の上位項目を教えてください。", trace_text)
            self.assertIn("この会話履歴も保存して", trace_text)
            self.assertIn("pca_workflow", trace_text)
            self.assertIn("route", trace_text)
            self.assertIn("load_context", trace_text)
            self.assertIn("plan", trace_text)
            self.assertIn("validate", trace_text)
            self.assertIn("execute", trace_text)
            self.assertIn("facts", trace_text)
            self.assertIn("generate", trace_text)
            self.assertIn("claim_validation", trace_text)
            self.assertIn("chatbot.goal_planner.v1", trace_text)
            self.assertIn("chatbot.pca.structured_answer.v2", trace_text)
            self.assertIn("PC1の混合比率の最上位は人口です。", trace_text)
            self.assertIn(response["answer"].splitlines()[0], trace_text)
            self.assertNotIn("sk-secret-that-must-never-be-traced", trace_text)
            self.assertNotIn("api_key", trace_text.lower())


if __name__ == "__main__":
    unittest.main()
