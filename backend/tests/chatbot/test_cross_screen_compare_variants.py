"""Tests for the S4 comparison gate using saved-answer shaped reports."""

from __future__ import annotations

import unittest

from evals.chatbot.cross_screen.compare_variants import _rescore_saved_answers, _validated_rows, compare


def _report(variant: str, cases: list[dict], *, correct: bool = True) -> dict:
    rows = [
        {
            "id": case["id"], "category": case["category"], "trial": trial,
            "answer": "回答です", "retrieved_contexts": [],
            "points": {"points_met": [correct], "refused": case["category"] == "out_of_scope"},
            "unsupported_numbers": [], "evidence_accuracy": 1.0,
            "error_type": None, "correct": correct,
        }
        for trial in (1, 2, 3) for case in cases
    ]
    return {
        "configuration": {"variant": variant, "model": "gpt-4o-mini", "trials": 3,
                          "smoke_test": False},
        "rows": rows,
        "summary": {
            "false_refusal_rate": 0.0, "latency_p50_ms": 100.0, "latency_p95_ms": 150.0,
            "answer_cost_usd": 0.1, "judge_and_ragas_cost_usd": 0.2,
            "suggestion_rate": 0.0,
        },
    }


class ComparisonTests(unittest.TestCase):
    def setUp(self) -> None:
        self.cases = [
            {"id": f"{category}-1", "category": category, "question": "質問です", "fixture": "none"}
            for category in ("analysis", "general", "how_to", "out_of_scope")
        ]

    def test_rejects_partial_report(self) -> None:
        report = _report("agent", self.cases)
        report["rows"].pop()
        with self.assertRaisesRegex(ValueError, "exactly three trials"):
            _validated_rows(report, "agent", self.cases)

    def test_rescores_saved_legacy_answer_with_current_numeric_detector(self) -> None:
        report = _report("legacy", self.cases)
        report["rows"][0]["answer"] = "根拠のない 12345 人です"
        rescored = _rescore_saved_answers(report["rows"], self.cases)
        self.assertFalse(rescored[0]["correct"])
        self.assertEqual(rescored[0]["unsupported_numbers"], [12345.0])

    def test_equal_overall_rate_does_not_pass(self) -> None:
        legacy_first = _report("legacy", self.cases)
        legacy_second = _report("legacy", self.cases)
        agent = _report("agent", self.cases)
        result = compare(legacy_first, legacy_second, agent, self.cases)
        self.assertFalse(result["passed"])
        self.assertEqual(result["legacy_overall"], result["agent_overall"])
        self.assertAlmostEqual(result["agent_cost_per_case_three_trials_usd"], 0.075)

    def test_improvement_passes_only_without_new_unsupported_numbers(self) -> None:
        first = _report("legacy", self.cases)
        second = _report("legacy", self.cases)
        agent = _report("agent", self.cases)
        for legacy in (first, second):
            for row in legacy["rows"]:
                if row["id"] == "general-1":
                    row["points"]["points_met"] = [False]
                    row["correct"] = False
        self.assertTrue(compare(first, second, agent, self.cases)["passed"])
        agent["rows"][0]["answer"] = "根拠のない 12345 人です"
        agent["rows"][0]["correct"] = False
        result = compare(first, second, agent, self.cases)
        self.assertGreater(result["agent_overall"], result["legacy_overall"])
        self.assertFalse(result["passed"])


if __name__ == "__main__":
    unittest.main()
