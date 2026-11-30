from __future__ import annotations

import unittest
import asyncio
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from openai.resources.chat.completions import Completions
from openai.resources.chat.completions import AsyncCompletions

from evals.chatbot.numeric_grounding import numbers, unsupported_numbers
from evals.chatbot.cross_screen.scorers import (
    category_rates, evidence_accuracy, noninferiority_margins, paired_bootstrap_interval,
)
from evals.chatbot.cross_screen.preflight import load_verified_cases, validated_pricing
from evals.chatbot.cross_screen.capture import (
    EvidenceCapture, capture_legacy_evidence, capture_openai_usage,
)
from evals.chatbot.cross_screen.fixture_state import FixtureState
from evals.chatbot.cross_screen.judge import judge_points
from evals.chatbot.cross_screen.run_evaluation import (
    projected_judge_cost, run, markdown_report, collect_answer,
)
from evals.chatbot.cross_screen.compare_baselines import compare
from app.services import data_processor as state


class CrossScreenScorersTest(unittest.TestCase):
    def test_product_type_error_is_recorded_as_incorrect(self):
        case = {"id": "c1", "category": "how_to", "question": "Q", "fixture": "none",
                "ui_context": {}, "expected_points": ["P"], "expected_values": [],
                "expected_evidence": []}
        with patch("evals.chatbot.cross_screen.run_evaluation.generate_chat_answer",
                   side_effect=TypeError("product bug")):
            output = collect_answer(case, SimpleNamespace(apply=lambda stage: None),
                                    api_key="dummy", model="gpt-4o-mini")
        self.assertEqual(output["error_type"], "TypeError")
        self.assertEqual(output["answer"], "")
        with patch("evals.chatbot.cross_screen.run_evaluation.FixtureState.load"), patch(
            "evals.chatbot.cross_screen.run_evaluation.collect_answer", return_value=output,
        ), patch("evals.chatbot.cross_screen.run_evaluation.judge_points") as judge:
            report = run([case], openai_key="dummy", deepseek_key="dummy",
                         model="gpt-4o-mini", trials=1, pricing={}, cache=None)
        judge.assert_not_called()
        self.assertFalse(report["rows"][0]["correct"])

    def test_analysis_without_evidence_is_scored_incorrect_and_run_continues(self):
        case = {"id": "c1", "category": "analysis", "question": "Q", "fixture": "data",
                "expected_points": ["P"], "expected_values": [],
                "expected_evidence": ["get_data_summary"]}
        answer = {"answer": "A", "answer_mode": "analysis", "latency_ms": 1,
                  "evidence_names": [], "retrieved_contexts": [], "usage": []}
        async def fake_ragas(*args, **kwargs):
            return {"faithfulness": None, "answer_relevancy": 0.5, "usage": []}
        class MemoryCache:
            def get(self, key):
                return None
            def put(self, key, value):
                pass
        with patch("evals.chatbot.cross_screen.run_evaluation.FixtureState.load"), patch(
            "evals.chatbot.cross_screen.run_evaluation.collect_answer", return_value=answer,
        ), patch("evals.chatbot.cross_screen.run_evaluation.judge_points", return_value={
            "points_met": [True], "refused": False, "cached": True,
            "input_tokens": 1, "output_tokens": 1,
        }), patch("evals.chatbot.cross_screen.run_evaluation.ragas_scores", fake_ragas):
            report = run([case], openai_key="dummy", deepseek_key="dummy",
                         model="gpt-4o-mini", trials=1, pricing={}, cache=MemoryCache())
        self.assertFalse(report["rows"][0]["correct"])
        self.assertEqual(report["rows"][0]["evidence_accuracy"], 0.0)

    def test_ragas_usage_hook_is_installed_before_factory_binds_client(self):
        from evals.chatbot.cross_screen.judge import ragas_scores
        async def fake_api(self, *args, **kwargs):
            self_test.assertEqual(kwargs["extra_body"], {"thinking": {"type": "disabled"}})
            return SimpleNamespace(usage=SimpleNamespace(prompt_tokens=7, completion_tokens=2))
        class FakeRelevancy:
            def __init__(self, llm, embeddings):
                self.llm = llm
            async def ascore(self, **kwargs):
                await self.llm.create(model="deepseek-flash")
                return SimpleNamespace(value=0.8)
        self_test = self
        with patch.object(AsyncCompletions, "create", fake_api), patch(
            "ragas.llms.llm_factory", side_effect=lambda model, client, **kwargs:
            client.chat.completions
        ), patch("ragas.embeddings.base.embedding_factory"), patch(
            "ragas.metrics.collections.AnswerRelevancy", FakeRelevancy
        ):
            result = asyncio.run(ragas_scores("Q", "A", [], deepseek_key="dummy",
                                              openai_key="dummy"))
        self.assertEqual(result["usage"], [{"model": "deepseek-flash",
                                             "input_tokens": 7, "output_tokens": 2}])

    def test_empty_deepseek_json_is_retried_and_usage_is_counted(self):
        case = {"question": "Q", "expected_points": ["P"], "reference_values": {}}
        responses = [
            SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content=""))],
                            usage=SimpleNamespace(prompt_tokens=10, completion_tokens=3)),
            SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(
                content='{"points_met":[true],"refused":false}'))],
                            usage=SimpleNamespace(prompt_tokens=12, completion_tokens=5)),
        ]
        class MemoryCache:
            def get(self, key):
                return None
            def put(self, key, value):
                self.saved = value
        cache = MemoryCache()
        with patch("evals.chatbot.cross_screen.judge.OpenAI") as client:
            client.return_value.chat.completions.create.side_effect = responses
            result = judge_points(case, "A", [], api_key="dummy", cache=cache)
            self.assertEqual(client.return_value.chat.completions.create.call_count, 2)
            self.assertEqual(client.return_value.chat.completions.create.call_args.kwargs[
                "extra_body"], {"thinking": {"type": "disabled"}})
        self.assertEqual((result["input_tokens"], result["output_tokens"]), (22, 8))
        self.assertEqual(cache.saved["points_met"], [True])

    def test_failed_case_reports_conservative_judge_progress(self):
        case = {"id": "c1", "category": "general", "question": "Q", "fixture": "none",
                "expected_points": ["P"], "expected_values": [], "expected_evidence": []}
        progress = []
        with patch("evals.chatbot.cross_screen.run_evaluation.FixtureState.load"), patch(
            "evals.chatbot.cross_screen.run_evaluation.collect_answer",
            side_effect=ValueError("answer failed"),
        ):
            with self.assertRaisesRegex(ValueError, "answer failed"):
                run([case], openai_key="dummy", deepseek_key="dummy", model="gpt-4o-mini",
                    trials=3, pricing={}, cache=None, max_judge_cost=0.03,
                    on_progress=progress.append)
        self.assertEqual(progress, [0.01])

    def test_numeric_normalization_and_rounding(self):
        self.assertEqual(numbers("人口１，２３４人、割合１２．５％"), [1234.0, 0.125])
        self.assertEqual(numbers("PC1と2026年"), [2026.0])
        self.assertEqual(unsupported_numbers("約12.5%", ["比率0.125"]), [])
        self.assertEqual(unsupported_numbers("13.5%", ["比率0.125"]), [0.135])

    def test_evidence_alias(self):
        self.assertEqual(evidence_accuracy(["old_tool"], ["manual.md"],
                                           {"old_tool": ["manual.md"]}), 1.0)
        self.assertIsNone(evidence_accuracy([], []))

    def test_majority_margin_and_pairing(self):
        first = [dict(id=case, category="general", correct=correct)
                 for case, correct in [("a", True), ("a", True), ("a", False),
                                       ("b", False), ("b", False), ("b", True)]]
        second = [dict(id=case, category="general", correct=correct)
                  for case, correct in [("a", True), ("a", True), ("a", True),
                                        ("b", True), ("b", True), ("b", False)]]
        self.assertEqual(category_rates(first), {"general": 0.5})
        self.assertEqual(noninferiority_margins(first, second), {"general": 0.5})
        self.assertEqual(paired_bootstrap_interval({"a": False}, {"a": True}, samples=100), (1.0, 1.0))
        with self.assertRaises(ValueError):
            category_rates(first[:2])

    def test_fixture_provenance_binds_both_workbooks(self):
        self.assertEqual(len(load_verified_cases()), 212)
        with self.assertRaisesRegex(ValueError, "provenance"):
            load_verified_cases(Path(__file__))

    def test_missing_pricing_blocks_paid_evaluation(self):
        with self.assertRaisesRegex(ValueError, "pricing"):
            validated_pricing(Path(__file__).resolve().parents[2] / "evals" / "chatbot"
                              / "pricing.example.json", "gpt-4o-mini")

    def test_fixture_stages_reset_previous_analysis(self):
        fixture = FixtureState.load()
        fixture.apply("simulation")
        self.assertIsNotNone(state.get_stored_simulation_result())
        fixture.apply("data")
        self.assertIsNone(state.get_stored_pca_result())
        self.assertIsNone(state.get_stored_simulation_result())
        fixture.apply("none")
        self.assertEqual(state.get_sheet_names(), [])
        self.assertIsNone(state.get_stored_dataframe())

    def test_capture_records_used_handler_and_manual_chunk(self):
        capture = EvidenceCapture()
        handlers = capture.wrap_handlers(lambda: {"get_fact": lambda _: {"value": 42}})()
        self.assertEqual(handlers["get_fact"]({}), {"value": 42})
        self.assertEqual(capture.names, ["get_fact"])
        search = capture.wrap_search(lambda: [{"source": "guide.md", "text": "read me"}])
        search()
        self.assertEqual(capture.names, ["get_fact", "guide.md"])
        with capture_legacy_evidence() as active:
            self.assertIsInstance(active, EvidenceCapture)

    def test_model_override_and_usage_capture(self):
        seen = []
        def fake_create(_, **kwargs):
            seen.append(kwargs["model"])
            return SimpleNamespace(usage=SimpleNamespace(prompt_tokens=12, completion_tokens=3))
        with patch.object(Completions, "create", fake_create):
            with capture_openai_usage("gpt-4.1-mini") as usage:
                Completions.create(None, model="gpt-4o-mini")
        self.assertEqual(seen, ["gpt-4.1-mini"])
        self.assertEqual(usage[0]["input_tokens"], 12)

    def test_budget_projection_uses_peak_rate(self):
        pricing = validated_pricing(Path(__file__).resolve().parents[2] / "evals"
                                    / "chatbot" / "cross_screen" / "pricing.example.json",
                                    "deepseek-flash")
        self.assertEqual(projected_judge_cost(1, 3, pricing), 0.0324)

    def test_comparison_rejects_different_case_sets(self):
        first = {"configuration": {"model": "gpt-4o-mini", "trials": 3},
                 "rows": [{"id": "a", "category": "general", "correct": True}] * 3}
        second = {"configuration": {"model": "gpt-4o-mini", "trials": 3},
                  "rows": [{"id": "b", "category": "general", "correct": True}] * 3}
        with self.assertRaisesRegex(ValueError, "case ids differ"):
            compare(first, second)
        second["rows"] = [{"id": "a", "category": "general", "correct": False}] * 3
        self.assertEqual(compare(first, second)["noninferiority_margins"], {"general": 1.0})

    def test_runner_report_uses_majority_without_leaking_keys(self):
        case = {"id": "c1", "category": "general", "question": "Q", "fixture": "none",
                "expected_points": ["point"], "expected_values": [], "expected_evidence": []}
        answer = {"answer": "説明します", "answer_mode": "general", "latency_ms": 2,
                  "evidence_names": [], "retrieved_contexts": [], "usage": []}
        async def fake_ragas(*args, **kwargs):
            return {"faithfulness": None, "answer_relevancy": 0.8, "usage": []}
        class MemoryCache:
            entries = {}
            def get(self, key):
                return self.entries.get(key)
            def put(self, key, value):
                self.entries[key] = value
        with patch("evals.chatbot.cross_screen.run_evaluation.FixtureState.load"), patch(
            "evals.chatbot.cross_screen.run_evaluation.collect_answer", return_value=answer
        ), patch("evals.chatbot.cross_screen.run_evaluation.judge_points", return_value={
            "points_met": [True], "refused": False, "cached": False,
            "input_tokens": 10, "output_tokens": 2,
        }), patch("evals.chatbot.cross_screen.run_evaluation.ragas_scores", fake_ragas):
            report = run([case], openai_key="SECRET_A", deepseek_key="SECRET_B",
                         model="gpt-4o-mini", trials=3, pricing={
                             "deepseek-flash": {"input_usd_per_million_tokens": 0.3,
                                                "output_usd_per_million_tokens": 1.2},
                         }, cache=MemoryCache())
        self.assertEqual(report["summary"]["overall_correct_rate"], 1)
        self.assertNotIn("SECRET_", str(report))
        self.assertIn("全体正答率", markdown_report(report))

    def test_missing_usage_is_not_priced_as_zero(self):
        from evals.chatbot.cross_screen.run_evaluation import priced_usage
        with self.assertRaisesRegex(ValueError, "missing token"):
            priced_usage({"model": "x", "input_tokens": None, "output_tokens": 0},
                         {"x": {"input_usd_per_million_tokens": 1,
                                "output_usd_per_million_tokens": 1}})
