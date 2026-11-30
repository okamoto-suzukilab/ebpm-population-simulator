from __future__ import annotations

import unittest
import json
from unittest.mock import Mock

from app.services.chatbot.planner.simulation_change_catalog import (
    ALL_CHANGES,
    SimulationChangeCatalog,
    SimulationChangeTarget,
    build_simulation_change_catalog,
    resolve_change_targets,
)
from app.services.chatbot.planner.simulation_question_planner import (
    plan_simulation_question,
)
from backend.tests.chatbot.test_simulation_capabilities import simulation_result


def _catalog() -> SimulationChangeCatalog:
    return build_simulation_change_catalog(simulation_result())


class SimulationQuestionPlannerTest(unittest.TestCase):
    def test_plans_before_and_actual_without_after_or_model(self) -> None:
        completion = Mock(side_effect=AssertionError("LLM must not run"))

        result = plan_simulation_question(
            api_key="secret",
            question="変更前の予測値と実測値を比較して",
            current_region="水戸市",
            current_target="人口増減率",
            catalog=_catalog(),
            completion=completion,
        )

        self.assertTrue(result.ready)
        self.assertEqual(result.capability_names, ("get_simulation_before_after",))
        completion.assert_not_called()

    def test_plans_all_changes_and_total_delta_as_multiple_capabilities(self) -> None:
        result = plan_simulation_question(
            api_key="secret",
            question="何を変更して予測値がどれだけ増えたの？",
            current_region="水戸市",
            current_target="人口増減率",
            catalog=_catalog(),
            completion=Mock(side_effect=AssertionError("LLM must not run")),
        )

        self.assertTrue(result.ready)
        self.assertEqual(
            result.capability_names,
            ("get_simulation_changed_inputs", "get_simulation_prediction_delta"),
        )
        change_select = next(
            operation
            for operation in result.plan.operations
            if operation.action == "select" and operation.object == "simulation_change"
        )
        self.assertEqual(change_select.values, (ALL_CHANGES,))

    def test_specific_feature_and_component_bind_typed_ids(self) -> None:
        cases = (
            ("住宅はどのように変更しましたか？", "feature:住宅"),
            ("PC1の予測寄与を教えて", "component:1"),
            ("第1主成分の予測寄与を教えて", "component:1"),
            ("住環境の予測寄与を教えて", "component:1"),
        )
        for question, expected in cases:
            with self.subTest(question=question):
                result = plan_simulation_question(
                    api_key="secret",
                    question=question,
                    current_region="水戸市",
                    current_target="人口増減率",
                    catalog=_catalog(),
                )
                self.assertTrue(result.ready)
                selected = next(
                    operation.values
                    for operation in result.plan.operations
                    if operation.object == "simulation_change"
                    and operation.action == "select"
                )
                self.assertEqual(selected, (expected,))
                self.assertEqual(
                    result.capability_names,
                    ("get_simulation_changed_inputs",),
                )

    def test_scope_only_missing_context_and_unknown_change_are_clarifications(self) -> None:
        cases = (
            ("シミュレーションについて質問したい", "水戸市", "人口増減率", "simulation_scope_only"),
            ("結果を教えて", None, "人口増減率", "missing_region"),
            ("結果を教えて", "水戸市", None, "missing_target"),
            ("所得はどう変更しましたか？", "水戸市", "人口増減率", "unknown_change_target"),
            ("PC2の予測寄与を教えて", "水戸市", "人口増減率", "unknown_change_target"),
        )
        for question, region, target, code in cases:
            with self.subTest(code=code):
                result = plan_simulation_question(
                    api_key="secret",
                    question=question,
                    current_region=region,
                    current_target=target,
                    catalog=_catalog(),
                )
                self.assertFalse(result.ready)
                self.assertEqual(result.capability_names, ("request_simulation_clarification",))
                self.assertEqual(result.issues[0].code, code)

    def test_reason_request_uses_semantic_goal_and_all_result_capabilities(self) -> None:
        completion = Mock(return_value=json.dumps({
            "strategy": "interpretive",
            "subject_ids": [ALL_CHANGES],
            "evidence_roles": ["before_after", "changed_inputs", "prediction_delta"],
        }))
        result = plan_simulation_question(
            api_key="secret",
            question="この試算結果の変化が大きい理由を説明して",
            current_region="水戸市",
            current_target="人口増減率",
            catalog=_catalog(),
            completion=completion,
        )

        self.assertTrue(result.ready)
        self.assertEqual(result.capability_names, (
            "get_simulation_before_after",
            "get_simulation_changed_inputs",
            "get_simulation_prediction_delta",
        ))
        completion.assert_called_once()

    def test_reason_question_accepts_natural_feature_name_without_unit_suffix(self) -> None:
        catalog = SimulationChangeCatalog((
            SimulationChangeTarget(
                "feature:若年女性割合(%)",
                "feature",
                "若年女性割合(%)",
                ("若年女性割合(%)", "若年女性割合"),
            ),
        ))
        completion = Mock(return_value=json.dumps({
            "strategy": "interpretive",
            "subject_ids": ["feature:若年女性割合(%)"],
            "evidence_roles": ["changed_inputs", "prediction_delta"],
        }, ensure_ascii=False))

        result = plan_simulation_question(
            api_key="secret",
            question="若年女性割合がこんなにきいているのはなぜ？",
            current_region="水戸市",
            current_target="人口増減率",
            catalog=catalog,
            completion=completion,
        )

        self.assertTrue(result.ready)
        self.assertEqual(result.answer_strategy, "interpretive")
        self.assertEqual(result.subject_ids, ("feature:若年女性割合(%)",))
        self.assertEqual(result.capability_names, (
            "get_simulation_changed_inputs",
            "get_simulation_prediction_delta",
        ))

    def test_catalog_avoids_partial_and_component_prefix_matches(self) -> None:
        catalog = _catalog()
        self.assertEqual(
            resolve_change_targets(catalog, "住宅着工件数を変更").unknown_names,
            ("住宅着工件数",),
        )
        self.assertEqual(
            resolve_change_targets(catalog, "PC11の寄与").unknown_names,
            ("PC11",),
        )
        self.assertEqual(
            resolve_change_targets(catalog, "住宅とPC1の寄与").change_ids,
            ("feature:住宅", "component:1"),
        )

    def test_catalog_accepts_feature_name_without_trailing_unit(self) -> None:
        catalog = build_simulation_change_catalog({
            "variable_effects": [{"name": "若年女性割合(%)"}],
            "pc_effects": [],
        })

        self.assertEqual(
            resolve_change_targets(catalog, "若年女性割合が効く理由").change_ids,
            ("feature:若年女性割合(%)",),
        )

    def test_duplicate_alias_is_reported_as_ambiguous(self) -> None:
        catalog = SimulationChangeCatalog((
            SimulationChangeTarget("feature:住環境", "feature", "住環境", ("住環境",)),
            SimulationChangeTarget("component:1", "component", "PC1", ("PC1", "住環境")),
        ))

        resolution = resolve_change_targets(catalog, "住環境の寄与")

        self.assertEqual(resolution.ambiguous_names, ("住環境",))


if __name__ == "__main__":
    unittest.main()
