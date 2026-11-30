from __future__ import annotations

import json
import unittest
from unittest.mock import Mock

from app.services.chatbot.planner.question_planner import (
    MAX_QUESTION_LENGTH,
    QuestionPlanningStatus,
    plan_pca_question,
)
from app.services.chatbot.planner.goal_planner import GOAL_PLANNER_PROMPT
from app.services.llm.errors import LLMErrorKind, LLMServiceError


class QuestionPlannerTest(unittest.TestCase):
    def test_common_knowledge_question_skips_model_planning(self) -> None:
        completion = Mock()

        result = plan_pca_question(
            api_key="key",
            question="主成分のラベル付けに違和感があります",
            current_region="水戸市",
            completion=completion,
        )

        completion.assert_not_called()
        self.assertTrue(result.ready)
        self.assertEqual(result.plan.region, "水戸市")
        self.assertEqual(result.plan.operations[0].aspects, ("labeling_guidance",))
        self.assertEqual(result.capability_names, ("get_pca_interpretation_guidance",))

    def test_returns_validated_composed_plan_and_execution_targets(self) -> None:
        completion = Mock(
            return_value=json.dumps(
                {
                    "strategy": "interpretive",
                    "subject_ids": ["component:1"],
                    "evidence_roles": ["component_details", "top_features"],
                },
                ensure_ascii=False,
            )
        )

        result = plan_pca_question(
            api_key="session-secret",
            question="PC1の上位項目と意味を教えて",
            current_region=" 水戸市 ",
            available_components=(1, 2),
            model="gpt-test",
            completion=completion,
        )

        self.assertTrue(result.ready)
        self.assertEqual(result.status, QuestionPlanningStatus.READY)
        self.assertEqual(result.plan.region, "水戸市")
        self.assertEqual(
            result.capability_names,
            (
                "get_pca_component_details",
                "get_pca_top_features",
            ),
        )
        kwargs = completion.call_args.kwargs
        self.assertEqual(kwargs["api_key"], "session-secret")
        self.assertEqual(kwargs["model"], "gpt-test")
        self.assertIs(kwargs["prompt"], GOAL_PLANNER_PROMPT)
        self.assertNotIn("session-secret", kwargs["user_prompt"])
        prompt_payload = json.loads(kwargs["user_prompt"])
        self.assertEqual(prompt_payload["current_context"]["region"], "水戸市")
        self.assertIn(
            "top_features",
            {item["id"] for item in prompt_payload["allow_list"]["evidence_roles"]},
        )

    def test_explicit_single_component_top_features_is_planned_deterministically(self) -> None:
        cases = (
            ("PC1の混合比率上位2項目を教えてください。", 1, 2),
            ("第２主成分の混合比率上位５変数", 2, 5),
        )

        for question, component, limit in cases:
            with self.subTest(question=question):
                completion = Mock()
                result = plan_pca_question(
                    api_key="key",
                    question=question,
                    current_region="水戸市",
                    completion=completion,
                )

                completion.assert_not_called()
                self.assertTrue(result.ready)
                self.assertEqual(result.plan.region, "水戸市")
                self.assertEqual(
                    result.capability_names,
                    ("get_pca_top_features",),
                )
                self.assertEqual(result.plan.operations[0].values, (component,))
                self.assertEqual(result.plan.operations[1].limit, limit)

    def test_explicit_composed_result_question_is_planned_deterministically(self) -> None:
        completion = Mock()

        result = plan_pca_question(
            api_key="key",
            question="PC1の寄与率と混合比率上位2項目を教えてください。",
            completion=completion,
        )

        completion.assert_not_called()
        self.assertTrue(result.ready)
        self.assertEqual(
            result.capability_names,
            ("get_pca_component_details", "get_pca_top_features"),
        )
        self.assertEqual(result.plan.operations[1].limit, 2)

    def test_explicit_region_score_uses_selected_region_deterministically(self) -> None:
        completion = Mock()

        result = plan_pca_question(
            api_key="key",
            question="水戸市のPC1偏差値を教えてください。",
            current_region=" 水戸市 ",
            completion=completion,
        )

        completion.assert_not_called()
        self.assertTrue(result.ready)
        self.assertEqual(result.plan.region, "水戸市")
        self.assertEqual(result.capability_names, ("get_pca_region_scores",))

    def test_explicit_region_score_does_not_override_a_different_selected_region(self) -> None:
        completion = Mock(return_value=json.dumps({
            "strategy": "clarification", "subject_ids": [], "evidence_roles": []
        }))

        result = plan_pca_question(
            api_key="key",
            question="つくば市のPC1偏差値を教えてください。",
            current_region="水戸市",
            completion=completion,
        )

        completion.assert_not_called()
        self.assertFalse(result.ready)
        self.assertEqual(result.capability_names, ("request_pca_clarification",))

    def test_invalid_json_becomes_executable_clarification_without_raw_output(self) -> None:
        result = plan_pca_question(
            api_key="key",
            question="これは何？",
            completion=Mock(return_value="secret raw output that is not json"),
        )

        self.assertEqual(result.status, QuestionPlanningStatus.NEEDS_CLARIFICATION)
        self.assertEqual(result.capability_names, ("request_pca_clarification",))
        self.assertEqual(result.plan.operations[0].action, "clarify")
        self.assertEqual(result.issues[0].code, "invalid_response")
        self.assertNotIn("secret raw output", result.issues[0].detail)

    def test_extra_schema_field_becomes_clarification(self) -> None:
        completion = Mock(
            return_value=json.dumps(
                {
                    "screen": "pca",
                    "operations": [{"action": "summarize"}],
                    "knowledge_types": [],
                    "capability_names": ["made_up"],
                }
            )
        )

        result = plan_pca_question(
            api_key="key",
            question="この画面を要約して",
            completion=completion,
        )

        self.assertEqual(result.status, QuestionPlanningStatus.NEEDS_CLARIFICATION)
        self.assertEqual(result.issues[0].code, "invalid_response")

    def test_invalid_operation_plan_reports_validation_codes_then_clarifies(self) -> None:
        completion = Mock(
            return_value=json.dumps(
                {
                    "screen": "pca",
                    "operations": [
                        {"action": "rank", "metric": "mixing_ratio", "limit": 5}
                    ],
                    "knowledge_types": [],
                }
            )
        )

        result = plan_pca_question(
            api_key="key",
            question="混合比率上位は？",
            current_region="水戸市",
            completion=completion,
        )

        self.assertEqual(result.status, QuestionPlanningStatus.NEEDS_CLARIFICATION)
        self.assertEqual(result.capability_names, ("request_pca_clarification",))
        self.assertIn("invalid_response", {issue.code for issue in result.issues})
        self.assertEqual(result.plan.region, "水戸市")

    def test_non_pca_plan_is_never_forwarded(self) -> None:
        completion = Mock(
            return_value=json.dumps(
                {
                    "screen": "impact",
                    "operations": [{"action": "summarize"}],
                    "knowledge_types": [],
                }
            )
        )

        result = plan_pca_question(
            api_key="key",
            question="影響分析を要約して",
            completion=completion,
        )

        self.assertEqual(result.status, QuestionPlanningStatus.NEEDS_CLARIFICATION)
        self.assertEqual(result.issues[0].code, "invalid_response")
        self.assertEqual(result.plan.screen, "pca")

    def test_explicit_clarify_plan_preserves_needs_clarification_status(self) -> None:
        completion = Mock(return_value=json.dumps({
            "strategy": "clarification", "subject_ids": [], "evidence_roles": []
        }))

        result = plan_pca_question(
            api_key="key",
            question="詳しく教えて",
            completion=completion,
        )

        self.assertEqual(result.status, QuestionPlanningStatus.NEEDS_CLARIFICATION)
        self.assertFalse(result.ready)
        self.assertEqual(result.issues, ())

    def test_region_selection_must_match_current_pca_region(self) -> None:
        completion = Mock(return_value=json.dumps({
            "strategy": "factual",
            "subject_ids": ["component:1"],
            "evidence_roles": ["region_score"],
        }))

        result = plan_pca_question(
            api_key="key",
            question="つくば市のPC1は？",
            current_region="水戸市",
            completion=completion,
        )

        self.assertEqual(result.status, QuestionPlanningStatus.NEEDS_CLARIFICATION)
        self.assertEqual(result.issues[0].code, "region_mismatch")
        self.assertEqual(result.plan.region, "水戸市")

    def test_single_selected_region_populates_missing_plan_region(self) -> None:
        completion = Mock(return_value=json.dumps({
            "strategy": "factual",
            "subject_ids": ["component:1"],
            "evidence_roles": ["region_score"],
        }))

        result = plan_pca_question(
            api_key="key",
            question="水戸市のPC1は？",
            current_region="水戸市",
            available_components=(1,),
            completion=completion,
        )

        self.assertTrue(result.ready)
        self.assertEqual(result.plan.region, "水戸市")
        self.assertEqual(result.capability_names, ("get_pca_region_scores",))

    def test_component_comparison_and_next_step_are_executable(self) -> None:
        comparison = plan_pca_question(
            api_key="key",
            question="PC1とPC2の違いは？",
            completion=Mock(
                return_value=json.dumps(
                    {
                        "strategy": "interpretive",
                        "subject_ids": ["component:1", "component:2"],
                        "evidence_roles": ["component_details"],
                    }
                )
            ),
        )
        next_step = plan_pca_question(
            api_key="key",
            question="次にどの分析をすればよい？",
            completion=Mock(
                return_value=json.dumps(
                    {
                        "strategy": "next_candidates",
                        "subject_ids": [],
                        "evidence_roles": ["next_step"],
                    }
                )
            ),
        )

        self.assertEqual(comparison.capability_names, ("get_pca_component_details",))
        self.assertEqual(next_step.capability_names, ("get_pca_next_step_guidance",))

    def test_variable_overlap_question_uses_general_interpretation_capability(self) -> None:
        result = plan_pca_question(
            api_key="key",
            question="各主成分に同じ説明変数が入っているのはなぜ？",
            completion=Mock(
                return_value=json.dumps(
                    {
                        "screen": "pca",
                        "operations": [
                            {
                                "action": "explain",
                                "object": "pca_variables",
                                "aspects": ["variable_overlap"],
                            }
                        ],
                        "knowledge_types": ["analysis_method"],
                    },
                    ensure_ascii=False,
                )
            ),
        )

        self.assertTrue(result.ready)
        self.assertEqual(result.capability_names, ("get_pca_interpretation_guidance",))

    def test_variance_ratio_definition_does_not_require_component(self) -> None:
        result = plan_pca_question(
            api_key="key",
            question="主成分分析の寄与率とは何ですか？",
            completion=Mock(
                return_value=json.dumps(
                    {
                        "screen": "pca",
                        "operations": [
                            {
                                "action": "explain",
                                "object": "pca_method",
                                "aspects": ["variance_ratio_definition"],
                            }
                        ],
                        "knowledge_types": ["analysis_method"],
                    },
                    ensure_ascii=False,
                )
            ),
        )

        self.assertTrue(result.ready)
        self.assertIsNone(result.plan.region)
        self.assertEqual(result.capability_names, ("get_pca_interpretation_guidance",))

    def test_labeling_and_overall_interpretation_are_distinct_aspects(self) -> None:
        cases = (
            ("主成分のラベル付けに違和感があります", "labeling_guidance"),
            ("主成分分析の結果をどのように解釈すればよい？", "general_interpretation"),
        )
        for question, aspect in cases:
            with self.subTest(question=question):
                result = plan_pca_question(
                    api_key="key",
                    question=question,
                    completion=Mock(
                        return_value=json.dumps(
                            {
                                "screen": "pca",
                                "operations": [
                                    {
                                        "action": "explain",
                                        "object": "pca_method",
                                        "aspects": [aspect],
                                    }
                                ],
                                "knowledge_types": ["analysis_method"],
                            },
                            ensure_ascii=False,
                        )
                    ),
                )

                self.assertTrue(result.ready)
                self.assertEqual(result.plan.operations[0].aspects, (aspect,))

    def test_llm_service_failure_is_re_raised_for_http_error_mapping(self) -> None:
        service_error = LLMServiceError(LLMErrorKind.NETWORK)
        completion = Mock(side_effect=service_error)

        with self.assertRaises(LLMServiceError) as raised:
            plan_pca_question(
                api_key="key",
                question="PC1を教えて",
                current_region=" 日立市 ",
                completion=completion,
            )

        self.assertIs(raised.exception, service_error)
        self.assertNotIn("key", str(raised.exception))

    def test_rejects_blank_and_oversized_question_before_completion(self) -> None:
        completion = Mock()

        with self.assertRaisesRegex(ValueError, "質問を入力"):
            plan_pca_question(api_key="key", question="  ", completion=completion)
        with self.assertRaisesRegex(ValueError, "文字以内"):
            plan_pca_question(
                api_key="key",
                question="a" * (MAX_QUESTION_LENGTH + 1),
                completion=completion,
            )

        completion.assert_not_called()


if __name__ == "__main__":
    unittest.main()
