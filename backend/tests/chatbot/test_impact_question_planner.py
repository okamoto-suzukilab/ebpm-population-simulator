from __future__ import annotations

import json
import unittest
from unittest.mock import Mock

from app.services.chatbot.planner.impact_question_planner import plan_impact_question


class ImpactQuestionPlannerTest(unittest.TestCase):
    def test_plans_top_coefficients_deterministically(self) -> None:
        completion = Mock(side_effect=AssertionError("LLM must not be called"))

        result = plan_impact_question(
            api_key="secret",
            question="係数の上位3項目を教えて",
            current_target="人口増減率",
            current_region="水戸市",
            completion=completion,
        )

        self.assertTrue(result.ready)
        self.assertEqual(result.capability_names, ("get_impact_top_coefficients",))
        self.assertEqual(dict(result.plan.operations[0])["values"], ("人口増減率",))
        self.assertEqual(result.plan.operations[1].limit, 3)
        completion.assert_not_called()

    def test_plans_target_summary_deterministically(self) -> None:
        result = plan_impact_question(
            api_key="secret",
            question="このモデルの自由度調整済み決定係数と当てはまりは？",
            current_target="転入率",
            completion=Mock(side_effect=AssertionError("LLM must not be called")),
        )

        self.assertTrue(result.ready)
        self.assertEqual(result.capability_names, ("get_impact_target_summary",))

    def test_voice_typo_and_superlative_plan_one_coefficient_without_model(self) -> None:
        completion = Mock(side_effect=AssertionError("LLM must not be called"))

        result = plan_impact_question(
            api_key="secret",
            question="人口増減率の変化域計数で一番効いているのは？",
            current_target="人口増減率",
            completion=completion,
        )

        self.assertTrue(result.ready)
        self.assertEqual(result.capability_names, ("get_impact_top_coefficients",))
        self.assertEqual(result.plan.operations[1].limit, 1)
        completion.assert_not_called()

    def test_target_scope_only_returns_clarification_without_model(self) -> None:
        completion = Mock(side_effect=AssertionError("LLM must not be called"))

        result = plan_impact_question(
            api_key="secret",
            question="人口増減率に関する質問をしたい",
            current_target="人口増減率",
            completion=completion,
        )

        self.assertFalse(result.ready)
        self.assertEqual(result.capability_names, ("request_impact_clarification",))
        self.assertEqual(result.issues[0].code, "target_scope_only")
        completion.assert_not_called()

    def test_missing_target_returns_executable_clarification(self) -> None:
        result = plan_impact_question(
            api_key="secret",
            question="係数上位を教えて",
            current_target=None,
            completion=Mock(side_effect=AssertionError("LLM must not be called")),
        )

        self.assertFalse(result.ready)
        self.assertEqual(result.capability_names, ("request_impact_clarification",))
        self.assertEqual(result.issues[0].code, "missing_target")

    def test_llm_plan_resolves_one_feature_for_current_target(self) -> None:
        completion = Mock(
            return_value=json.dumps(
                {
                    "strategy": "interpretive",
                    "subject_ids": ["feature:住宅"],
                    "evidence_roles": ["feature_detail"],
                },
                ensure_ascii=False,
            )
        )

        result = plan_impact_question(
            api_key="secret",
            question="その変数が効いている理由を説明して",
            current_target="転入率",
            available_features=("住宅",),
            history=({"role": "user", "content": "住宅について見ています"},),
            completion=completion,
        )

        self.assertTrue(result.ready)
        self.assertEqual(result.capability_names, ("get_impact_feature_detail",))
        request = json.loads(completion.call_args.kwargs["user_prompt"])
        self.assertEqual(request["current_context"]["target"], "転入率")
        self.assertNotIn("secret", completion.call_args.kwargs["user_prompt"])

    def test_known_feature_is_planned_deterministically(self) -> None:
        completion = Mock(side_effect=AssertionError("LLM must not be called"))
        result = plan_impact_question(
            api_key="secret",
            question="転入率に対する住宅の係数と符号を教えて",
            current_target="転入率",
            available_features=("住宅", "所得"),
            completion=completion,
        )

        self.assertTrue(result.ready)
        self.assertEqual(result.capability_names, ("get_impact_feature_detail",))
        self.assertEqual(result.plan.operations[1].values, ("住宅",))
        completion.assert_not_called()

    def test_rejects_subject_outside_current_feature_catalog(self) -> None:
        completion = Mock(
            return_value=json.dumps(
                {
                    "strategy": "interpretive",
                    "subject_ids": ["feature:存在しない変数"],
                    "evidence_roles": ["feature_detail"],
                },
                ensure_ascii=False,
            )
        )

        result = plan_impact_question(
            api_key="secret",
            question="存在しない変数の結果を説明して",
            current_target="転入率",
            available_features=("住宅",),
            completion=completion,
        )

        self.assertFalse(result.ready)
        self.assertEqual(result.capability_names, ("request_impact_clarification",))
        self.assertEqual(result.issues[0].code, "unknown_subject")


if __name__ == "__main__":
    unittest.main()
