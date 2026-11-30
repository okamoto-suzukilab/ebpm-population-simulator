from __future__ import annotations

import copy
import unittest

from app.services.chatbot.planner import (
    Operation,
    OperationPlan,
    PlanExecutionError,
    build_impact_capability_handlers,
    execute_operation_plan,
    validate_operation_plan,
)


def _impact_result() -> dict:
    return {
        "n_components": 2,
        "targets": {
            "転入率": {
                "adj_r_squared": 0.64,
                "contributions": {
                    "labels": ["雇用", "住宅", "所得"],
                    "values": [0.3, -0.8, 0.1],
                },
            }
        },
        "derived_contributions": {
            "人口増減率": {
                "labels": ["雇用", "住宅", "所得"],
                "values": [-0.2, 0.7, 0.4],
            }
        },
    }


def _target_summary_plan(target: str = "転入率") -> OperationPlan:
    return OperationPlan(
        screen="impact",
        operations=(
            Operation(action="select", object="target", values=(target,)),
            Operation(action="summarize", object="target"),
        ),
    )


def _top_coefficients_plan(target: str = "転入率", limit: int = 2) -> OperationPlan:
    return OperationPlan(
        screen="impact",
        operations=(
            Operation(action="select", object="target", values=(target,)),
            Operation(action="rank", metric="coefficient", limit=limit),
        ),
    )


def _feature_plan(target: str = "転入率", feature: str = "住宅") -> OperationPlan:
    return OperationPlan(
        screen="impact",
        operations=(
            Operation(action="select", object="target", values=(target,)),
            Operation(action="select", object="feature", values=(feature,)),
            Operation(
                action="explain",
                object="feature",
                aspects=("coefficient", "direction", "standardization"),
            ),
        ),
    )


class ImpactCapabilityContractTest(unittest.TestCase):
    def setUp(self) -> None:
        self.source = _impact_result()
        self.handlers = build_impact_capability_handlers(self.source)

    def test_registry_resolves_summary_rank_and_feature_detail(self) -> None:
        cases = (
            (_target_summary_plan(), ("get_impact_target_summary",)),
            (_top_coefficients_plan(), ("get_impact_top_coefficients",)),
            (_feature_plan(), ("get_impact_feature_detail",)),
        )
        for plan, expected in cases:
            with self.subTest(expected=expected):
                validation = validate_operation_plan(plan)
                self.assertTrue(validation.valid, validation.errors)
                self.assertEqual(validation.capability_names, expected)

    def test_summary_declares_fit_unit_and_standardization(self) -> None:
        execution = execute_operation_plan(_target_summary_plan(), self.handlers)

        record = dict(execution.capabilities[0].records[0])
        self.assertEqual(record["target"], "転入率")
        self.assertEqual(record["target_type"], "base")
        self.assertEqual(record["adjusted_r_squared"], 0.64)
        self.assertEqual(record["n_components"], 2)
        self.assertEqual(record["coefficient_unit"], "%ポイント / 標準化値1単位")
        self.assertIn("標準偏差", record["standardization"])

    def test_ranks_by_absolute_value_but_preserves_coefficient_sign(self) -> None:
        execution = execute_operation_plan(_top_coefficients_plan(), self.handlers)

        records = [dict(item) for item in execution.capabilities[0].records]
        self.assertEqual(
            [(item["feature"], item["coefficient"], item["rank"]) for item in records],
            [("住宅", -0.8, 1), ("雇用", 0.3, 2)],
        )
        self.assertTrue(all(item["target"] == "転入率" for item in records))
        self.assertTrue(all("標準偏差" in item["standardization"] for item in records))

    def test_feature_detail_includes_direction_and_exact_feature(self) -> None:
        execution = execute_operation_plan(_feature_plan(), self.handlers)

        record = dict(execution.capabilities[0].records[0])
        self.assertEqual(record["target"], "転入率")
        self.assertEqual(record["feature"], "住宅")
        self.assertEqual(record["coefficient"], -0.8)
        self.assertEqual(record["direction"], "negative")

    def test_derived_target_has_no_model_fit_but_keeps_coefficients(self) -> None:
        summary = execute_operation_plan(
            _target_summary_plan("人口増減率"), self.handlers
        )
        ranked = execute_operation_plan(
            _top_coefficients_plan("人口増減率", 1), self.handlers
        )

        self.assertEqual(summary.capabilities[0].records[0]["target_type"], "derived")
        self.assertIsNone(summary.capabilities[0].records[0]["adjusted_r_squared"])
        self.assertEqual(ranked.capabilities[0].records[0]["feature"], "住宅")

    def test_non_finite_fit_is_explicitly_unavailable_without_losing_coefficients(self) -> None:
        source = _impact_result()
        source["targets"]["転入率"]["adj_r_squared"] = float("nan")
        handlers = build_impact_capability_handlers(source)

        summary = execute_operation_plan(_target_summary_plan(), handlers)
        ranked = execute_operation_plan(_top_coefficients_plan(), handlers)

        self.assertIsNone(summary.capabilities[0].records[0]["adjusted_r_squared"])
        self.assertEqual(len(ranked.capabilities[0].records), 2)

    def test_unknown_target_and_feature_fail_explicitly(self) -> None:
        for plan in (_target_summary_plan("不明"), _feature_plan(feature="不明")):
            with self.subTest(plan=plan), self.assertRaises(PlanExecutionError) as raised:
                execute_operation_plan(plan, self.handlers)
            self.assertEqual(raised.exception.code, "capability_failed")

    def test_missing_target_rejects_rank_before_execution(self) -> None:
        plan = OperationPlan(
            screen="impact",
            operations=(Operation(action="rank", metric="coefficient", limit=5),),
        )

        validation = validate_operation_plan(plan)

        self.assertFalse(validation.valid)
        self.assertIn("missing_required_arguments", [item.code for item in validation.errors])

    def test_handlers_do_not_mutate_source_result(self) -> None:
        before = copy.deepcopy(self.source)

        execute_operation_plan(_top_coefficients_plan(), self.handlers)

        self.assertEqual(self.source, before)


def _pc_result() -> dict:
    """Impact結果のうち、主成分の係数とギャップの表示に使う部分。"""
    return {
        "n_components": 2,
        "pc_labels": {"PC1": "都市規模"},
        "targets": {
            name: {
                "adj_r_squared": 0.5,
                "coefficients": {"PC1": c1, "PC2": c2},
                "std_err": {"PC1": 0.04, "PC2": 0.06},
                "p_values": {"PC1": 0.001, "PC2": 0.48},
                "contributions": {"labels": ["雇用", "住宅"], "values": [0.3, -0.8]},
            }
            for name, c1, c2 in (("転入率", 0.16, -0.27), ("転出率", 0.09, -0.16))
        },
        "derived_contributions": {},
        "fit_data": {
            "転入率": [
                {"region": "水戸市", "actual": 4.2, "predicted": 3.8},
                {"region": "大洗町", "actual": 6.4, "predicted": 3.8},
                {"region": "潮来市", "actual": 2.7, "predicted": 4.0},
            ],
        },
    }


class ImpactComponentCoefficientCapabilityTest(unittest.TestCase):
    def setUp(self) -> None:
        self.handlers = build_impact_capability_handlers(_pc_result())

    def test_returns_component_coefficients_in_screen_order(self) -> None:
        records = self.handlers["get_impact_component_coefficients"]({"target": "転入率"})

        self.assertEqual([item["component"] for item in records], ["PC1", "PC2"])
        self.assertEqual([item["coefficient"] for item in records], [0.16, -0.27])
        self.assertEqual([item["p_value"] for item in records], [0.001, 0.48])
        self.assertEqual([item["label"] for item in records], ["都市規模", None])
        self.assertEqual(records[1]["direction"], "negative")
        self.assertEqual({item["coefficient_kind"] for item in records}, {"主成分の偏回帰係数"})
        self.assertEqual({item["unit"] for item in records}, {"%ポイント / 主成分スコア1単位"})

    def test_derived_target_adds_signed_coefficients_like_the_screen(self) -> None:
        records = self.handlers["get_impact_component_coefficients"]({"target": "社会増減率"})

        self.assertEqual({item["target_type"] for item in records}, {"derived"})
        self.assertAlmostEqual(records[0]["coefficient"], 0.16 - 0.09)
        self.assertAlmostEqual(records[1]["coefficient"], -0.27 + 0.16)
        self.assertTrue(all(item["std_err"] is None and item["p_value"] is None for item in records))

    def test_unknown_or_unbuildable_target_fails(self) -> None:
        for target in ("不明", "自然増減率"):
            with self.subTest(target=target), self.assertRaisesRegex(ValueError, target):
                self.handlers["get_impact_component_coefficients"]({"target": target})

    def test_output_matches_registered_output_fields(self) -> None:
        from app.services.chatbot.planner.capabilities import DEFAULT_CAPABILITY_REGISTRY

        spec = DEFAULT_CAPABILITY_REGISTRY.get("get_impact_component_coefficients")
        for record in self.handlers["get_impact_component_coefficients"]({"target": "転入率"}):
            self.assertEqual(tuple(record), spec.output_fields)


class ImpactFitGapCapabilityTest(unittest.TestCase):
    def setUp(self) -> None:
        self.handlers = build_impact_capability_handlers(_pc_result())

    def test_gap_is_actual_minus_predicted_like_the_screen(self) -> None:
        record = self.handlers["get_impact_fit_gap"]({"target": "転入率", "region": "水戸市"})

        self.assertEqual((record["actual_percent"], record["predicted_percent"]), (4.2, 3.8))
        self.assertAlmostEqual(record["gap_percent_point"], 0.4)
        self.assertEqual(record["gap_rank"], 3)
        self.assertEqual(record["region_count"], 3)

    def test_top_regions_are_ranked_by_absolute_gap(self) -> None:
        record = self.handlers["get_impact_fit_gap"]({"target": "転入率"})

        self.assertIsNone(record["region"])
        self.assertIsNone(record["gap_percent_point"])
        self.assertEqual([item["region"] for item in record["top_gap_regions"]], ["大洗町", "潮来市", "水戸市"])
        self.assertAlmostEqual(record["top_gap_regions"][1]["gap_percent_point"], -1.3)

    def test_unknown_region_and_target_fail(self) -> None:
        with self.assertRaisesRegex(ValueError, "笠間市"):
            self.handlers["get_impact_fit_gap"]({"target": "転入率", "region": "笠間市"})
        with self.assertRaisesRegex(ValueError, "出生率"):
            self.handlers["get_impact_fit_gap"]({"target": "出生率"})

    def test_output_matches_registered_output_fields(self) -> None:
        from app.services.chatbot.planner.capabilities import DEFAULT_CAPABILITY_REGISTRY

        spec = DEFAULT_CAPABILITY_REGISTRY.get("get_impact_fit_gap")
        record = self.handlers["get_impact_fit_gap"]({"target": "転入率", "region": "水戸市"})
        self.assertEqual(tuple(record), spec.output_fields)
        for region in record["top_gap_regions"]:
            self.assertEqual(
                tuple(region),
                ("region", "actual_percent", "predicted_percent", "gap_percent_point", "gap_rank"),
            )

    def test_handlers_do_not_mutate_source_result(self) -> None:
        source = _pc_result()
        before = copy.deepcopy(source)
        handlers = build_impact_capability_handlers(source)

        handlers["get_impact_fit_gap"]({"target": "転入率", "region": "水戸市"})
        handlers["get_impact_component_coefficients"]({"target": "社会増減率"})

        self.assertEqual(source, before)

    def test_values_match_the_evaluation_workbook_impact_result(self) -> None:
        from evals.chatbot.cross_screen.fixture_state import FixtureState

        impact = FixtureState.load().impact
        handlers = build_impact_capability_handlers(impact)

        records = handlers["get_impact_component_coefficients"]({"target": "転入率"})
        self.assertEqual([item["coefficient"] for item in records],
                         list(impact["targets"]["転入率"]["coefficients"].values()))
        gap = handlers["get_impact_fit_gap"]({"target": "転入率", "region": "水戸市"})
        point = next(item for item in impact["fit_data"]["転入率"] if item["region"] == "水戸市")
        self.assertEqual(gap["gap_percent_point"], point["actual"] - point["predicted"])
        self.assertEqual(gap["top_gap_regions"][0]["region"], "大洗町")


if __name__ == "__main__":
    unittest.main()
