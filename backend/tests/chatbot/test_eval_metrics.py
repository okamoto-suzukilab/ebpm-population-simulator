from __future__ import annotations

import unittest

from evals.chatbot.metrics import (
    estimate_cost_usd,
    evaluate_answer,
    mean_applicable,
    percentile,
    recall_at_k,
    reciprocal_rank,
    summarize_answer_runs,
)


class RetrievalMetricsTest(unittest.TestCase):
    def test_recall_uses_unique_sources(self) -> None:
        self.assertEqual(recall_at_k(["a.md", "b.md"], ["a.md", "a.md", "c.md"]), 0.5)

    def test_retrieval_metrics_are_not_applicable_without_expected_sources(self) -> None:
        self.assertIsNone(recall_at_k([], ["a.md"]))
        self.assertIsNone(reciprocal_rank([], ["a.md"]))

    def test_reciprocal_rank_uses_first_matching_unique_source(self) -> None:
        self.assertEqual(reciprocal_rank(["b.md"], ["a.md", "a.md", "b.md"]), 0.5)

    def test_mean_excludes_not_applicable_values(self) -> None:
        self.assertEqual(mean_applicable([1.0, None, 0.5]), 0.75)


class AnswerMetricsTest(unittest.TestCase):
    def test_all_checks_pass(self) -> None:
        case = {
            "required_all": ["PCA", "実行"],
            "required_any": ["先に", "事前"],
            "forbidden": ["不要"],
            "expected_sources": ["faq.md"],
        }
        result = evaluate_answer("先にPCAを実行します。", ["faq.md"], case)
        self.assertTrue(result["passed"])

    def test_percentiles_ignore_missing_values(self) -> None:
        self.assertEqual(percentile([100, None, 200, 300], 50), 200)
        self.assertEqual(percentile([100, 200, 300], 95), 290)

    def test_cost_uses_external_pricing_configuration(self) -> None:
        pricing = {
            "input_usd_per_million_tokens": 1.0,
            "output_usd_per_million_tokens": 2.0,
        }
        self.assertEqual(estimate_cost_usd(1_000_000, 500_000, pricing), 2.0)
        self.assertIsNone(estimate_cost_usd(10, 10, None))

    def test_answer_summary_includes_quality_latency_tokens_and_cost(self) -> None:
        results = [
            {"answer": {"evaluation": {"passed": True}, "latency_ms": 100, "tokens": {"prompt": 10, "completion": 5, "total": 15}}},
            {"answer": {"evaluation": {"passed": False}, "latency_ms": 300, "tokens": {"prompt": 20, "completion": 10, "total": 30}}},
        ]
        summary = summarize_answer_runs(
            results,
            {"input_usd_per_million_tokens": 1, "output_usd_per_million_tokens": 2},
        )
        self.assertEqual(summary["quality_pass_rate"], 0.5)
        self.assertEqual(summary["latency_ms"]["p50"], 200)
        self.assertEqual(summary["tokens"], {"input": 30, "output": 15, "total": 45})
        self.assertEqual(summary["estimated_cost_usd"], 0.00006)

    def test_abstention_is_checked(self) -> None:
        case = {"expected_sources": [], "expect_abstention": True}
        result = evaluate_answer("その内容は資料に記載がありません。", [], case)
        self.assertTrue(result["passed"])


if __name__ == "__main__":
    unittest.main()
