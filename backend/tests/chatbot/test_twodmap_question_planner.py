from __future__ import annotations

import unittest
import json

from app.services.chatbot.planner.twodmap_question_planner import plan_twodmap_question


class TwoDMapQuestionPlannerTest(unittest.TestCase):
    def test_plans_axis_summary(self) -> None:
        result = plan_twodmap_question(
            api_key="secret",
            question="横軸と縦軸の意味を教えて",
            current_region="水戸市",
            current_target="人口増減率",
        )
        self.assertTrue(result.ready)
        self.assertEqual(result.capability_names, ("get_twodmap_axis_summary",))

    def test_plans_quadrant_alias(self) -> None:
        result = plan_twodmap_question(
            api_key="secret",
            question="右上にある変数は？",
            current_region="水戸市",
            current_target="人口増減率",
        )
        self.assertTrue(result.ready)
        self.assertEqual(result.capability_names, ("get_twodmap_quadrant_points",))
        self.assertEqual(result.plan.operations[1].values, ("強み×機会",))

    def test_plans_known_feature_position(self) -> None:
        result = plan_twodmap_question(
            api_key="secret",
            question="住宅はどの象限ですか？",
            current_region="水戸市",
            current_target="人口増減率",
            available_features=("住宅", "所得"),
        )
        self.assertTrue(result.ready)
        self.assertEqual(result.capability_names, ("get_twodmap_feature_position",))
        self.assertEqual(result.plan.operations[2].aspects, ("quadrant", "caution"))

    def test_known_feature_takes_priority_over_axis_terms(self) -> None:
        result = plan_twodmap_question(
            api_key="secret",
            question="住宅の横軸と縦軸の値を教えて",
            current_region="水戸市",
            current_target="人口増減率",
            available_features=("住宅", "所得"),
        )

        self.assertEqual(result.capability_names, ("get_twodmap_feature_position",))
        self.assertEqual(result.plan.operations[1].values, ("住宅",))
        self.assertIn("coordinates", result.plan.operations[2].aspects)

    def test_known_feature_takes_priority_over_quadrant_terms(self) -> None:
        result = plan_twodmap_question(
            api_key="secret",
            question="住宅は右上の象限ですか？",
            current_region="水戸市",
            current_target="人口増減率",
            available_features=("住宅", "所得"),
        )

        self.assertEqual(result.capability_names, ("get_twodmap_feature_position",))
        self.assertEqual(result.plan.operations[1].values, ("住宅",))
        self.assertIn("quadrant", result.plan.operations[2].aspects)

    def test_feature_matching_uses_same_unicode_normalisation_as_question(self) -> None:
        feature = "第１次産業就業者割合(%)"
        result = plan_twodmap_question(
            api_key="secret",
            question=f"{feature}はどの象限ですか？",
            current_region="水戸市",
            current_target="人口増減率",
            available_features=(feature,),
        )

        self.assertEqual(result.capability_names, ("get_twodmap_feature_position",))
        self.assertEqual(result.plan.operations[1].values, (feature,))

    def test_missing_region_returns_clarification(self) -> None:
        result = plan_twodmap_question(
            api_key="secret",
            question="住宅はどの象限ですか？",
            current_region=None,
            current_target="人口増減率",
            available_features=("住宅",),
        )
        self.assertFalse(result.ready)
        self.assertEqual(result.issues[0].code, "missing_region")
        self.assertEqual(result.capability_names, ("request_twodmap_clarification",))

    def test_multiple_quadrants_are_not_guessed(self) -> None:
        result = plan_twodmap_question(
            api_key="secret",
            question="右上と左下を見たい",
            current_region="水戸市",
            current_target="人口増減率",
        )
        self.assertFalse(result.ready)
        self.assertEqual(result.issues[0].code, "multiple_quadrants")

    def test_natural_feature_name_without_unit_is_resolved_by_goal_planner(self) -> None:
        feature = "若年女性割合(%)"
        result = plan_twodmap_question(
            api_key="secret",
            question="若年女性割合が強み側にあるのはなぜ？",
            current_region="水戸市",
            current_target="人口増減率",
            available_features=(feature,),
            completion=lambda **_kwargs: json.dumps({
                "strategy": "interpretive",
                "subject_ids": [f"feature:{feature}"],
                "evidence_roles": ["feature_position"],
            }, ensure_ascii=False),
        )

        self.assertTrue(result.ready)
        self.assertEqual(result.capability_names, ("get_twodmap_feature_position",))
        self.assertEqual(result.plan.operations[1].values, (feature,))


if __name__ == "__main__":
    unittest.main()
