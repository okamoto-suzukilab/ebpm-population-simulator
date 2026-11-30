from __future__ import annotations

import json
import unittest
from unittest.mock import Mock

from app.services.chatbot.planner.overview_question_intent import (
    OverviewAnswerIntent,
    is_region_comparison_question,
    resolve_overview_answer_intent,
    resolve_overview_scope,
)
from app.services.chatbot.planner.overview_question_planner import plan_overview_question
from evals.chatbot.run_overview_evaluation import fixed_overview_dataframe


def _scope(compare_region: str | None = None):
    return resolve_overview_scope(fixed_overview_dataframe(), region="水戸市", compare_region=compare_region)


def _goal_completion(strategy: str, subject_ids: list[str], evidence_roles: list[str]) -> Mock:
    return Mock(return_value=json.dumps({
        "strategy": strategy, "subject_ids": subject_ids, "evidence_roles": evidence_roles,
    }, ensure_ascii=False))


def _plan(question: str, *, completion: Mock, compare_region: str | None = None,
          requested_strategy: str | None = None, intent: OverviewAnswerIntent | None = None):
    scope = _scope(compare_region)
    resolved_intent = intent or resolve_overview_answer_intent(question, scope=scope)
    return plan_overview_question(
        api_key="secret",
        question=question,
        intent=resolved_intent,
        scope=scope,
        requested_strategy=requested_strategy or resolved_intent.strategy,
        completion=completion,
    )


class OverviewFastPathTest(unittest.TestCase):
    def test_three_fast_paths_compile_without_calling_a_model(self) -> None:
        cases = (
            ("人口増減率の偏差値は？", None, ("get_overview_region_metric",)),
            ("指標を一覧で見せて", None, ("get_overview_metric_summary",)),
            ("人口増減率を比較地域と比較して", "日立市", ("get_overview_compare_diff",)),
        )

        for question, compare_region, capability_names in cases:
            with self.subTest(question=question):
                completion = Mock(side_effect=AssertionError("fast path must not call a model"))

                planning = _plan(question, completion=completion, compare_region=compare_region)

                completion.assert_not_called()
                self.assertEqual(planning.planner_strategy, "fast_path")
                self.assertEqual(planning.capability_names, capability_names)

    def test_question_with_two_metrics_asks_the_goal_planner(self) -> None:
        completion = _goal_completion("factual", ["metric:人口増減率", "metric:社会増減率"], ["metric_values"])

        planning = _plan("人口増減率と社会増減率の偏差値は？", completion=completion)

        completion.assert_called_once()
        self.assertEqual(planning.planner_strategy, "factual")

    def test_reason_question_does_not_use_the_fast_path(self) -> None:
        intent = resolve_overview_answer_intent("人口増減率の偏差値はなぜ低い？", scope=_scope())

        self.assertIsNone(intent.fast_path_capability)
        self.assertTrue(intent.is_reason_question)

    def test_deviation_score_is_not_a_region_comparison(self) -> None:
        self.assertFalse(is_region_comparison_question("人口増減率の偏差値は？"))
        self.assertFalse(is_region_comparison_question("人口増減率の平均との差は？"))

    def test_comparison_without_compare_region_asks_for_selection_without_a_model(self) -> None:
        completion = Mock(side_effect=AssertionError("clarification must not call a model"))

        planning = _plan("比較地域と何が違う？", completion=completion)

        completion.assert_not_called()
        self.assertIsNone(planning.plan)
        self.assertEqual(planning.clarification_code, "missing_compare_region")

    def test_other_region_names_are_not_used_as_plan_regions(self) -> None:
        cases = (
            ("日立市の人口増減率は？", None, "region_mismatch", ("日立市",)),
            ("土浦市と比べて人口増減率は？", None, "compare_region_mismatch", ("土浦市",)),
            ("土浦市と比べて人口増減率は？", "日立市", "compare_region_mismatch", ("土浦市",)),
        )

        for question, compare_region, code, names in cases:
            with self.subTest(question=question, compare_region=compare_region):
                intent = resolve_overview_answer_intent(question, scope=_scope(compare_region))
                completion = Mock(side_effect=AssertionError("clarification must not call a model"))

                planning = _plan(question, completion=completion, compare_region=compare_region, intent=intent)

                self.assertEqual(intent.clarification_code, code)
                self.assertEqual(intent.mentioned_names, names)
                self.assertIsNone(planning.plan)

    def test_selected_compare_region_name_uses_compare_diff_instead_of_selected_region_value(self) -> None:
        completion = Mock(side_effect=AssertionError("fast path must not call a model"))

        planning = _plan("日立市の人口増減率の値は？", completion=completion, compare_region="日立市")

        self.assertEqual(planning.capability_names, ("get_overview_compare_diff",))


class OverviewGoalConversionTest(unittest.TestCase):
    def test_goal_roles_compile_to_the_documented_capabilities(self) -> None:
        cases = (
            ("interpretive", ["metric:人口増減率"], ["metric_values"], None, ("get_overview_region_metric",)),
            ("interpretive", ["scope:all"], ["metric_values"], None, ("get_overview_metric_summary",)),
            ("interpretive", ["scope:all"], ["compare_diff"], "日立市", ("get_overview_compare_diff",)),
            ("guidance", [], ["available_analyses"], None, ("get_overview_available_analyses",)),
            ("next_candidates", [], ["next_analysis"], None, ("get_overview_next_analysis",)),
        )

        for strategy, subject_ids, roles, compare_region, capability_names in cases:
            with self.subTest(strategy=strategy, roles=roles):
                planning = _plan(
                    "この地域の特徴は？",
                    completion=_goal_completion(strategy, subject_ids, roles),
                    compare_region=compare_region,
                )

                self.assertEqual(planning.planner_strategy, strategy)
                self.assertEqual(planning.capability_names, capability_names)

    def test_rejected_goals_become_clarifications_without_a_plan(self) -> None:
        cases = (
            (Mock(return_value=json.dumps({
                "strategy": "factual", "subject_ids": ["metric:地価上昇率"], "evidence_roles": ["metric_values"],
            }, ensure_ascii=False)), "unknown_subject"),
            (_goal_completion("factual", ["metric:人口増減率"], ["population_forecast"]), "unknown_evidence_role"),
            (Mock(return_value="not json"), "invalid_response"),
            (_goal_completion("factual", ["scope:all", "metric:人口増減率"], ["metric_values"]),
             "invalid_goal_combination"),
        )

        for completion, code in cases:
            with self.subTest(code=code):
                planning = _plan("この地域の特徴は？", completion=completion)

                self.assertIsNone(planning.plan)
                self.assertEqual(planning.clarification_code, code)

    def test_guidance_without_roles_lists_available_analyses(self) -> None:
        planning = _plan("人口ピラミッドの形は？", completion=_goal_completion("guidance", [], []))

        self.assertEqual(planning.capability_names, ("get_overview_available_analyses",))

    def test_comparison_intent_adds_compare_diff_when_goal_omits_it(self) -> None:
        planning = _plan(
            "比較地域と何が違う？",
            completion=_goal_completion("interpretive", ["scope:all"], ["metric_values"]),
            compare_region="日立市",
        )

        self.assertIn("get_overview_compare_diff", planning.capability_names)
        self.assertIn("compare_diff", planning.evidence_roles)


class OverviewNextCandidateQuestionTest(unittest.TestCase):
    def test_next_question_is_interpreted_by_the_goal_planner(self) -> None:
        completion = _goal_completion("next_candidates", [], [])

        planning = _plan("次に何を見ればいい？", completion=completion, requested_strategy="next_candidates")

        completion.assert_called_once()
        self.assertEqual(planning.capability_names, ("get_overview_next_analysis",))
        self.assertEqual(planning.planner_strategy, "next_candidates")
        self.assertEqual(planning.answer_strategy, "next_candidates")

    def test_next_question_matching_a_fast_path_still_asks_the_goal_planner(self) -> None:
        question = "他に人口増減率の値は？"
        intent = resolve_overview_answer_intent(question, scope=_scope())
        completion = _goal_completion("factual", ["metric:人口増減率"], ["metric_values"])

        planning = _plan(question, completion=completion, requested_strategy="next_candidates", intent=intent)

        self.assertEqual(intent.fast_path_capability, "get_overview_region_metric")
        completion.assert_called_once()
        self.assertNotEqual(planning.planner_strategy, "fast_path")

    def test_next_ranked_metric_question_follows_the_goal_instead_of_next_screen(self) -> None:
        completion = _goal_completion("factual", ["scope:all"], ["metric_values"])

        planning = _plan("人口増減率の次に低い指標は？", completion=completion, requested_strategy="next_candidates")

        self.assertEqual(planning.capability_names, ("get_overview_metric_summary",))
        self.assertNotIn("get_overview_next_analysis", planning.capability_names)


if __name__ == "__main__":
    unittest.main()
