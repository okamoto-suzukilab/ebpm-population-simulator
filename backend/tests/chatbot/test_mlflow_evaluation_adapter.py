from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

from evals.chatbot.evaluation_contract import (
    prepare_mlflow_dataset,
    score_answer_quality,
    score_contract_flag,
    score_exact_field,
    score_retrieval_recall,
)
from evals.chatbot.run_mlflow_evaluation import record_report_with_mlflow
from evals.chatbot.run_pca_comparison import run_variant
from evals.chatbot.run_impact_evaluation import load_impact_cases, run_evaluation
from evals.chatbot.run_simulation_evaluation import (
    evaluate_simulation_relations,
    load_simulation_cases,
    run_evaluation as run_simulation_evaluation,
)
from evals.chatbot.run_twodmap_evaluation import (
    load_twodmap_cases,
    run_evaluation as run_twodmap_evaluation,
)
from app.services.chatbot.planner.validation import (
    PlanValidationResult,
    ValidatedCapabilityInvocation,
)


def _cases() -> list[dict]:
    return [
        {
            "id": "manual",
            "category": "operation",
            "question": "操作方法を教えて",
            "expected_sources": ["manual.md"],
            "required_all": ["手順"],
            "expected_route": "manual/how_to",
        },
        {
            "id": "pca",
            "category": "interpretation",
            "question": "PC1の寄与率は？",
            "ui_context": {"screen": "pca", "region": "水戸市"},
            "required_any": ["60%", "0.6"],
            "expected_route": "analysis_interpretation",
            "expected_screen": "pca",
            "expected_capabilities": ["get_pca_component_details"],
            "expected_answer_mode": "pca_structured",
        },
    ]


def _report() -> dict:
    return {
        "configuration": {
            "embedding_model": "test-embedding",
            "chat_model": "test-chat",
            "model_policy": "fast",
            "top_k": 4,
        },
        "summary": {"case_count": 2, "answer_pass_rate": 1.0},
        "results": [
            {
                "id": "manual",
                "route": {"intent": "manual/how_to"},
                "retrieval": {
                    "sources": ["manual.md"],
                    "embedding_tokens": 3,
                },
                "answer": {
                    "text": "手順を説明します。",
                    "answer_mode": "manual/how_to",
                    "latency_ms": 10.0,
                    "tokens": {"prompt": 10, "completion": 5, "total": 15},
                },
            },
            {
                "id": "pca",
                "route": {"intent": "analysis_interpretation"},
                "retrieval": {"sources": [], "embedding_tokens": 0},
                "answer": {
                    "text": "PC1の寄与率は60%です。",
                    "answer_mode": "pca_structured",
                    "latency_ms": 20.0,
                    "tokens": {"prompt": 20, "completion": 10, "total": 30},
                },
                "workflow": {
                    "capability_names": ["get_pca_component_details"],
                    "plan_valid": True,
                    "required_arguments_bound": True,
                    "capability_output_valid": True,
                    "grounding_passed": True,
                },
            },
        ],
    }


class EvaluationContractTest(unittest.TestCase):
    def test_simulation_relation_scorer_keeps_roles_and_entities_together(self) -> None:
        relation = [{
            "entity": "住宅",
            "requested_change": "10",
            "requested_unit": "%",
            "prediction_delta": "0.2",
            "prediction_unit": "%ポイント",
        }]

        self.assertTrue(evaluate_simulation_relations(
            "住宅の指定変更量は10%で、個別変化量は0.2%ポイントです。",
            relation,
        ))
        self.assertFalse(evaluate_simulation_relations(
            "住宅の指定変更量は0.2%で、個別変化量は10%ポイントです。",
            relation,
        ))
        self.assertFalse(evaluate_simulation_relations(
            "住宅は10%変更です。PC1の個別変化量は0.2%ポイントです。",
            relation,
        ))
    def test_prepares_canonical_rows_without_api_key(self) -> None:
        dataset = prepare_mlflow_dataset(
            _cases(),
            _report(),
            variant="langgraph",
            pricing={
                "input_usd_per_million_tokens": 1.0,
                "output_usd_per_million_tokens": 2.0,
            },
        )

        self.assertEqual(dataset.case_count, 2)
        self.assertEqual(dataset.variant, "langgraph")
        self.assertEqual(dataset.dataset_name, "backend/evals/chatbot/cases.json")
        pca = dataset.rows[1]
        self.assertEqual(pca["inputs"]["question"], "PC1の寄与率は？")
        self.assertEqual(pca["outputs"]["capabilities"], ["get_pca_component_details"])
        self.assertEqual(pca["outputs"]["estimated_cost_usd"], 0.00004)
        self.assertNotIn("api_key", repr(dataset.rows).lower())

    def test_rejects_partial_or_mismatched_report(self) -> None:
        report = _report()
        report["results"] = report["results"][:1]
        with self.assertRaisesRegex(ValueError, "report/case ids differ"):
            prepare_mlflow_dataset(_cases(), report, variant="baseline")

    def test_pure_scorers_keep_existing_metrics_and_contracts(self) -> None:
        dataset = prepare_mlflow_dataset(_cases(), _report(), variant="baseline")
        manual = dataset.rows[0]
        pca = dataset.rows[1]

        self.assertTrue(score_answer_quality(manual["outputs"], manual["expectations"]))
        self.assertEqual(
            score_retrieval_recall(manual["outputs"], manual["expectations"]),
            1.0,
        )
        self.assertTrue(
            score_exact_field(
                pca["outputs"],
                pca["expectations"],
                output_field="capabilities",
                expectation_field="expected_capabilities",
            )
        )
        self.assertTrue(score_contract_flag(pca["outputs"], "grounding_passed"))
        self.assertIsNone(score_contract_flag(manual["outputs"], "grounding_passed"))

    def test_pca_comparison_dispatches_both_variants_without_persisting_key(self) -> None:
        case = _cases()[1]
        safe_response = {
            "answer": "PC1の寄与率は60%です。",
            "answer_mode": "pca_structured",
            "caveats": [],
            "omitted_claim_count": 0,
        }
        measured = Mock()
        measured.to_dict.return_value = {"prompt": 10, "completion": 5, "total": 15}
        with (
            patch(
                "evals.chatbot.run_pca_comparison.MeasuredCompletion",
                return_value=measured,
            ),
            patch(
                "evals.chatbot.run_pca_comparison.generate_pca_structured_answer",
                return_value=safe_response,
            ) as baseline,
            patch(
                "evals.chatbot.run_pca_comparison.run_pca_workflow",
                return_value={"response": safe_response},
            ) as graph,
        ):
            baseline_report = run_variant(
                [case], variant="baseline", api_key="secret-key", model="test-model"
            )
            graph_report = run_variant(
                [case], variant="langgraph", api_key="secret-key", model="test-model"
            )

        baseline.assert_called_once()
        graph.assert_called_once()
        self.assertEqual(baseline_report["results"][0]["answer"]["text"], safe_response["answer"])
        self.assertEqual(graph_report["results"][0]["answer"]["text"], safe_response["answer"])
        self.assertNotIn("secret-key", repr((baseline_report, graph_report)))

    def test_impact_evaluation_records_capability_contract_without_persisting_key(self) -> None:
        case = load_impact_cases()[0]
        measured = Mock()
        measured.to_dict.return_value = {"prompt": 10, "completion": 5, "total": 15}

        def answer(**kwargs):
            request = json.loads(kwargs["user_prompt"])
            fact = request["facts"]["facts"][0]
            return json.dumps(
                {
                    "context_version": request["facts"]["context_version"],
                    "claims": [
                        {
                            "text": "目的変数は転入率で、自由度調整済み決定係数は64%です。",
                            "fact_ids": [fact["fact_id"]],
                        }
                    ],
                },
                ensure_ascii=False,
            )

        measured.side_effect = answer
        with patch(
            "evals.chatbot.run_impact_evaluation.MeasuredCompletion",
            return_value=measured,
        ):
            report = run_evaluation(
                [case], api_key="secret-key", model="test-model"
            )

        result = report["results"][0]
        self.assertEqual(result["workflow"]["capability_names"], ["get_impact_target_summary"])
        self.assertTrue(result["workflow"]["plan_valid"])
        self.assertTrue(result["workflow"]["required_arguments_bound"])
        self.assertTrue(result["workflow"]["grounding_passed"])
        self.assertNotIn("secret-key", repr(report))

    def test_twodmap_evaluation_records_capability_contract_without_persisting_key(self) -> None:
        case = load_twodmap_cases()[0]
        measured = Mock()
        measured.to_dict.return_value = {"prompt": 10, "completion": 5, "total": 15}

        def answer(**kwargs):
            request = json.loads(kwargs["user_prompt"])
            fact = request["facts"]["facts"][0]
            return json.dumps(
                {
                    "context_version": request["facts"]["context_version"],
                    "claims": [{
                        "text": "水戸市の横軸は標準化値、縦軸は人口増減率に対する寄与度です。",
                        "fact_ids": [fact["fact_id"]],
                    }],
                },
                ensure_ascii=False,
            )

        measured.side_effect = answer
        with patch(
            "evals.chatbot.run_twodmap_evaluation.MeasuredCompletion",
            return_value=measured,
        ):
            report = run_twodmap_evaluation(
                [case], api_key="secret-key", model="test-model"
            )

        result = report["results"][0]
        self.assertEqual(result["workflow"]["capability_names"], ["get_twodmap_axis_summary"])
        self.assertTrue(result["workflow"]["plan_valid"])
        self.assertTrue(result["workflow"]["required_arguments_bound"])
        self.assertTrue(result["workflow"]["grounding_passed"])
        self.assertNotIn("secret-key", repr(report))

    def test_twodmap_evaluation_marks_invalid_structured_answer_as_failed(self) -> None:
        case = load_twodmap_cases()[0]
        measured = Mock(return_value="not-json")
        measured.to_dict.return_value = {"prompt": 10, "completion": 5, "total": 15}

        with patch(
            "evals.chatbot.run_twodmap_evaluation.MeasuredCompletion",
            return_value=measured,
        ):
            report = run_twodmap_evaluation(
                [case], api_key="secret-key", model="test-model"
            )

        workflow = report["results"][0]["workflow"]
        self.assertFalse(workflow["capability_output_valid"])
        self.assertFalse(workflow["grounding_passed"])

    def test_simulation_evaluation_records_multi_capability_contract(self) -> None:
        case = load_simulation_cases()[2]
        measured = Mock()
        measured.to_dict.return_value = {"prompt": 10, "completion": 5, "total": 15}

        def answer(**kwargs):
            request = json.loads(kwargs["user_prompt"])
            facts = request["facts"]["facts"]
            feature = next(fact for fact in facts if fact["values"].get("feature") == "住宅")
            delta = next(
                fact for fact in facts
                if fact["capability_name"] == "get_simulation_prediction_delta"
            )
            return json.dumps({
                "context_version": request["facts"]["context_version"],
                "claims": [
                    {"text": "説明変数は住宅で、10%変更しています。", "fact_ids": [feature["fact_id"]]},
                    {"text": "モデルの予測変化量は0.3%ポイントです。", "fact_ids": [delta["fact_id"]]},
                ],
            }, ensure_ascii=False)

        measured.side_effect = answer
        with patch(
            "evals.chatbot.run_simulation_evaluation.MeasuredCompletion",
            return_value=measured,
        ):
            report = run_simulation_evaluation(
                [case], api_key="secret-key", model="test-model"
            )

        workflow = report["results"][0]["workflow"]
        self.assertEqual(
            workflow["capability_names"],
            ["get_simulation_changed_inputs", "get_simulation_prediction_delta"],
        )
        self.assertTrue(workflow["plan_valid"])
        self.assertTrue(workflow["required_arguments_bound"])
        self.assertTrue(workflow["relation_grounding_passed"])
        self.assertTrue(workflow["grounding_passed"])
        measured.assert_not_called()
        self.assertNotIn("secret-key", repr(report))

    def test_simulation_evaluation_checks_required_arguments_independently(self) -> None:
        case = load_simulation_cases()[2]
        validation = PlanValidationResult(
            errors=(),
            invocations=(
                ValidatedCapabilityInvocation(
                    capability_name="get_simulation_changed_inputs",
                    arguments={"region": "水戸市"},
                ),
                ValidatedCapabilityInvocation(
                    capability_name="get_simulation_prediction_delta",
                    arguments={"region": "水戸市", "target": "人口増減率"},
                ),
            ),
        )
        with patch(
            "evals.chatbot.run_simulation_evaluation.validate_operation_plan",
            return_value=validation,
        ):
            report = run_simulation_evaluation(
                [case], api_key="secret-key", model="test-model"
            )

        workflow = report["results"][0]["workflow"]
        self.assertTrue(workflow["plan_valid"])
        self.assertFalse(workflow["required_arguments_bound"])
        self.assertTrue(workflow["capability_output_valid"])


class MlflowEvaluationIntegrationTest(unittest.TestCase):
    def test_records_comparable_run_with_static_outputs(self) -> None:
        try:
            import mlflow
        except ImportError:
            self.skipTest("requirements-eval.txt is not installed")

        with tempfile.TemporaryDirectory(prefix="pca-mlflow-eval-") as directory:
            root = Path(directory)
            tracking_uri = f"sqlite:///{root / 'mlflow.db'}"
            dataset = prepare_mlflow_dataset(_cases(), _report(), variant="langgraph")
            result = record_report_with_mlflow(
                dataset=dataset,
                report=_report(),
                tracking_uri=tracking_uri,
                experiment_name="contract-test",
                artifact_location=root / "artifacts",
            )

            self.assertEqual(result["variant"], "langgraph")
            self.assertEqual(result["case_count"], 2)
            self.assertEqual(result["metrics"]["answer_quality/mean"], 1.0)
            self.assertEqual(result["metrics"]["route_match/mean"], 1.0)
            self.assertTrue((root / "mlflow.db").exists())
            run = mlflow.MlflowClient(tracking_uri=tracking_uri).get_run(result["run_id"])
            self.assertEqual(
                run.data.tags["evaluation.dataset"],
                "backend/evals/chatbot/cases.json",
            )


if __name__ == "__main__":
    unittest.main()
