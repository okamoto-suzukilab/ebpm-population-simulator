from __future__ import annotations

import json
import unittest
from pathlib import Path
from unittest.mock import Mock

from app.services.chatbot.answer import UiContext, answer
from app.services.chatbot.context import context_version_for_snapshot
from evals.chatbot.run_overview_evaluation import FIXED_OVERVIEW_SHEET_NAMES, fixed_overview_snapshot

from app.services.chatbot.planner.question_planner import plan_pca_question
from app.services.chatbot.planner.impact_question_planner import plan_impact_question
from app.services.chatbot.planner.simulation_question_planner import plan_simulation_question
from app.services.chatbot.planner.simulation_change_catalog import build_simulation_change_catalog
from app.services.chatbot.planner.twodmap_question_planner import plan_twodmap_question


BACKEND_DIR = Path(__file__).resolve().parents[2]
CASES_PATH = BACKEND_DIR / "evals" / "chatbot" / "cases.json"
PCA_CASES_PATH = BACKEND_DIR / "evals" / "chatbot" / "pca_cases.json"
IMPACT_CASES_PATH = BACKEND_DIR / "evals" / "chatbot" / "impact_cases.json"
TWODMAP_CASES_PATH = BACKEND_DIR / "evals" / "chatbot" / "twodmap_cases.json"
SIMULATION_CASES_PATH = BACKEND_DIR / "evals" / "chatbot" / "simulation_cases.json"
OVERVIEW_CASES_PATH = BACKEND_DIR / "evals" / "chatbot" / "overview_cases.json"
INDEX_PATH = BACKEND_DIR / "app" / "services" / "chatbot" / "index.json"


class EvaluationCasesTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.cases = json.loads(CASES_PATH.read_text(encoding="utf-8"))
        index = json.loads(INDEX_PATH.read_text(encoding="utf-8"))
        cls.index_sources = {chunk["source"] for chunk in index["chunks"]}

    def test_case_ids_are_unique(self) -> None:
        ids = [case["id"] for case in self.cases]
        self.assertEqual(len(ids), len(set(ids)))

    def test_questions_are_not_empty(self) -> None:
        self.assertTrue(all(case.get("question", "").strip() for case in self.cases))

    def test_expected_sources_exist_in_current_index(self) -> None:
        expected = {
            source
            for case in self.cases
            for source in case.get("expected_sources", [])
        }
        self.assertEqual(expected - self.index_sources, set())

    def test_suite_contains_an_out_of_scope_case(self) -> None:
        self.assertTrue(any(case.get("expect_abstention") for case in self.cases))

    def test_suite_has_at_least_sixty_versioned_cases(self) -> None:
        self.assertGreaterEqual(len(self.cases), 60)
        self.assertTrue(all(case.get("category") for case in self.cases))

    def test_pca_comparison_cases_have_explicit_contract_expectations(self) -> None:
        cases = json.loads(PCA_CASES_PATH.read_text(encoding="utf-8"))
        self.assertGreaterEqual(len(cases), 5)
        self.assertTrue(all(case.get("ui_context", {}).get("screen") == "pca" for case in cases))
        self.assertTrue(all("expected_capabilities" in case for case in cases))
        self.assertTrue(all(case.get("expected_answer_mode") for case in cases))

    def test_result_specific_pca_cases_plan_expected_capabilities_without_model(self) -> None:
        cases = json.loads(PCA_CASES_PATH.read_text(encoding="utf-8"))
        for case in cases:
            expected = tuple(case["expected_capabilities"])
            if not expected:
                continue
            with self.subTest(case_id=case["id"]):
                completion = Mock(
                    side_effect=AssertionError("explicit fixture must not need LLM planning")
                )
                context = case.get("ui_context", {})
                result = plan_pca_question(
                    api_key="test-key",
                    question=case["question"],
                    current_region=context.get("region"),
                    completion=completion,
                )

                completion.assert_not_called()
                self.assertTrue(result.ready)
                self.assertEqual(result.capability_names, expected)

    def test_impact_cases_have_explicit_contract_expectations(self) -> None:
        cases = json.loads(IMPACT_CASES_PATH.read_text(encoding="utf-8"))
        self.assertGreaterEqual(len(cases), 5)
        self.assertTrue(all(case.get("ui_context", {}).get("screen") == "impact" for case in cases))
        self.assertTrue(all("expected_capabilities" in case for case in cases))
        self.assertTrue(all(case.get("expected_answer_mode") for case in cases))

    def test_overview_cases_have_explicit_contract_expectations(self) -> None:
        cases = json.loads(OVERVIEW_CASES_PATH.read_text(encoding="utf-8"))
        self.assertGreaterEqual(len(cases), 10)
        self.assertTrue(all(case.get("ui_context", {}).get("screen") == "overview" for case in cases))
        self.assertTrue(all("expected_capabilities" in case for case in cases))
        self.assertTrue(all(case.get("expected_answer_mode") for case in cases))

    def test_deterministic_overview_cases_answer_without_model(self) -> None:
        cases = json.loads(OVERVIEW_CASES_PATH.read_text(encoding="utf-8"))
        deterministic = [
            case for case in cases
            if case["category"] in {"fast_path", "clarification", "general_knowledge", "out_of_scope"}
        ]
        self.assertGreaterEqual(len(deterministic), 8)
        for case in deterministic:
            with self.subTest(case_id=case["id"]):
                snapshot = fixed_overview_snapshot()
                version = context_version_for_snapshot(snapshot)
                completion = Mock(side_effect=AssertionError("deterministic case must not call a model"))
                context = case["ui_context"]

                result = answer(
                    question=case["question"],
                    history=(),
                    ui_context=UiContext("overview", context.get("region"), None, context.get("compare_region")),
                    analysis_snapshot=snapshot,
                    api_key="test-key",
                    completion_with_usage=completion,
                    current_version=lambda version=version: version,
                    sheet_names_loader=lambda: FIXED_OVERVIEW_SHEET_NAMES,
                )

                completion.assert_not_called()
                self.assertNotIn("stale_context", result.caveats)
                self.assertEqual(result.trace.capability_names, tuple(case["expected_capabilities"]))
                self.assertEqual(result.answer_mode, case["expected_answer_mode"])

    def test_deterministic_impact_cases_plan_expected_capabilities_without_model(self) -> None:
        cases = json.loads(IMPACT_CASES_PATH.read_text(encoding="utf-8"))
        for case in cases:
            if case.get("requires_planner_model") or not case["expected_capabilities"]:
                continue
            with self.subTest(case_id=case["id"]):
                completion = Mock(
                    side_effect=AssertionError("explicit fixture must not need LLM planning")
                )
                context = case["ui_context"]
                result = plan_impact_question(
                    api_key="test-key",
                    question=case["question"],
                    current_target=context.get("target"),
                    current_region=context.get("region"),
                    completion=completion,
                )

                completion.assert_not_called()
                self.assertEqual(result.capability_names, tuple(case["expected_capabilities"]))

    def test_twodmap_cases_have_explicit_contract_expectations(self) -> None:
        cases = json.loads(TWODMAP_CASES_PATH.read_text(encoding="utf-8"))
        self.assertGreaterEqual(len(cases), 5)
        self.assertTrue(all(case.get("ui_context", {}).get("screen") == "twodmap" for case in cases))
        self.assertTrue(all("expected_capabilities" in case for case in cases))
        self.assertTrue(all(case.get("expected_answer_mode") for case in cases))

    def test_deterministic_twodmap_cases_plan_expected_capabilities(self) -> None:
        cases = json.loads(TWODMAP_CASES_PATH.read_text(encoding="utf-8"))
        for case in cases:
            if not case["expected_capabilities"]:
                continue
            with self.subTest(case_id=case["id"]):
                context = case["ui_context"]
                result = plan_twodmap_question(
                    api_key="test-key",
                    question=case["question"],
                    current_target=context.get("target"),
                    current_region=context.get("region"),
                    available_features=("住宅", "所得"),
                )
                self.assertEqual(result.capability_names, tuple(case["expected_capabilities"]))

    def test_simulation_cases_have_explicit_contract_expectations(self) -> None:
        cases = json.loads(SIMULATION_CASES_PATH.read_text(encoding="utf-8"))
        self.assertGreaterEqual(len(cases), 20)
        self.assertTrue(all(case.get("ui_context", {}).get("screen") == "simulation" for case in cases))
        self.assertTrue(all("expected_capabilities" in case for case in cases))
        self.assertTrue(all(case.get("expected_answer_mode") for case in cases))

    def test_deterministic_simulation_cases_plan_expected_capabilities(self) -> None:
        cases = json.loads(SIMULATION_CASES_PATH.read_text(encoding="utf-8"))
        for case in cases:
            expected = tuple(case["expected_capabilities"])
            if not expected or case.get("category") in {"how_to", "next_candidates", "multi_turn", "out_of_scope"}:
                continue
            with self.subTest(case_id=case["id"]):
                completion = Mock(
                    side_effect=AssertionError("explicit fixture must not need LLM planning")
                )
                context = case["ui_context"]
                result = plan_simulation_question(
                    api_key="test-key",
                    question=case["question"],
                    current_target=context.get("target"),
                    current_region=context.get("region"),
                    catalog=build_simulation_change_catalog({
                        "variable_effects": [{"name": "住宅"}],
                        "pc_effects": [{"pc": "PC1", "label": "住環境"}],
                    }),
                    completion=completion,
                )
                completion.assert_not_called()
                self.assertEqual(result.capability_names, expected)


if __name__ == "__main__":
    unittest.main()


def test_summary_cases_cover_required_contracts() -> None:
    from evals.chatbot.run_summary_evaluation import load_summary_cases

    cases = load_summary_cases()
    assert len(cases) >= 20
    assert len({case["id"] for case in cases}) == len(cases)
    required = {"id", "category", "ui_context", "required_all", "forbidden",
                "expected_route", "expected_screen", "expected_capabilities", "expected_answer_mode",
                "expected_caveats"}
    assert all(required <= case.keys() and (case.get("question") or case.get("turns")) for case in cases)
    assert all(case["ui_context"]["screen"] == case["expected_screen"] == "summary" for case in cases)
    assert {"status", "target_crosscheck", "feature_crosscheck", "open_questions", "knowledge",
            "recommendation", "simulation_mismatch", "simulation_stale", "cross_screen",
            "followup", "clarification"} <= {case["category"] for case in cases}
    assert {case["ui_context"].get("source_screen") for case in cases} >= {"twodmap", "simulation"}
    assert all(isinstance(case["expected_capabilities"], list) for case in cases)


def test_summary_runner_needs_key_before_writing(tmp_path, monkeypatch) -> None:
    from evals.chatbot.run_summary_evaluation import main

    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    output = tmp_path / "report.json"
    with unittest.TestCase().assertRaisesRegex(SystemExit, "OPENAI_API_KEY is required"):
        main(["--output", str(output)])
    assert not output.exists()
