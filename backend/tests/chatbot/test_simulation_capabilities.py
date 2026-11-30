from __future__ import annotations

import copy
import unittest

from app.services.chatbot.planner import (
    Operation,
    OperationPlan,
    PlanExecutionError,
    build_simulation_capability_handlers,
    execute_operation_plan,
    validate_operation_plan,
)


def simulation_result() -> dict:
    return {
        "region": "水戸市",
        "target": "人口増減率",
        "context_version": "analysis-v1",
        "baseline": {"predicted": -0.5, "actual": -0.6},
        "after": -0.2,
        "delta": 0.3,
        "unit": "%ポイント",
        "variable_effects": [{
            "name": "住宅",
            "mode": "percent",
            "change_rate": 10.0,
            "value_before": 20.0,
            "value_after": 22.0,
            "value_delta": 2.0,
            "unit": None,
            "contribution": 0.4,
            "standardized_delta": 0.5,
            "region_mean": 18.0,
            "share_of_total": 2 / 3,
            "target_delta": 0.2,
        }],
        "pc_effects": [{
            "pc": "PC1",
            "label": "住環境",
            "mode": "deviation",
            "value": 5.0,
            "delta_score": 0.25,
            "coefficient": 0.4,
            "share_of_total": 1 / 3,
            "target_delta": 0.1,
        }],
        "warnings": [],
    }


def _target() -> Operation:
    return Operation(action="select", object="target", values=("人口増減率",))


def before_after_plan() -> OperationPlan:
    return OperationPlan(
        screen="simulation",
        region="水戸市",
        operations=(
            _target(),
            Operation(action="summarize", object="simulation_result"),
        ),
    )


def changes_plan() -> OperationPlan:
    return OperationPlan(
        screen="simulation",
        region="水戸市",
        operations=(
            _target(),
            Operation(
                action="select",
                object="simulation_change",
                values=("scope:all",),
            ),
            Operation(action="filter", object="simulation_change"),
        ),
    )


def delta_plan() -> OperationPlan:
    return OperationPlan(
        screen="simulation",
        region="水戸市",
        operations=(
            _target(),
            Operation(
                action="explain",
                object="prediction_delta",
                aspects=("delta", "direction", "prediction", "caution"),
            ),
        ),
    )


def impact_result() -> dict:
    return {
        "n_components": 2,
        "targets": {
            "人口増減率": {
                "contributions": {
                    "labels": ["所得", "住宅", "医療"],
                    "values": [-0.8, 0.6, 0.2],
                },
            },
        },
        "derived_contributions": {},
    }


class SimulationCapabilityContractTest(unittest.TestCase):
    def setUp(self) -> None:
        self.source = simulation_result()
        self.handlers = build_simulation_capability_handlers(self.source)

    def test_registry_resolves_each_capability_and_multi_capability_plan(self) -> None:
        combined = OperationPlan(
            screen="simulation",
            region="水戸市",
            operations=(
                _target(),
                Operation(
                    action="select",
                    object="simulation_change",
                    values=("scope:all",),
                ),
                Operation(action="filter", object="simulation_change"),
                Operation(
                    action="explain",
                    object="prediction_delta",
                    aspects=("delta", "direction", "prediction", "caution"),
                ),
            ),
        )
        cases = (
            (before_after_plan(), ("get_simulation_before_after",)),
            (changes_plan(), ("get_simulation_changed_inputs",)),
            (delta_plan(), ("get_simulation_prediction_delta",)),
            (
                combined,
                (
                    "get_simulation_changed_inputs",
                    "get_simulation_prediction_delta",
                ),
            ),
        )
        for plan, expected in cases:
            with self.subTest(expected=expected):
                validation = validate_operation_plan(plan)
                self.assertTrue(validation.valid, validation.errors)
                self.assertEqual(validation.capability_names, expected)
                for invocation in validation.invocations:
                    self.assertEqual(dict(invocation.arguments), {
                        "region": "水戸市",
                        "target": "人口増減率",
                        **(
                            {"aspects": ("delta", "direction", "prediction", "caution")}
                            if invocation.capability_name == "get_simulation_prediction_delta"
                            else (
                                {"simulation_change": "scope:all"}
                                if invocation.capability_name == "get_simulation_changed_inputs"
                                else {}
                            )
                        ),
                    })

    def test_before_after_distinguishes_prediction_and_actual(self) -> None:
        execution = execute_operation_plan(before_after_plan(), self.handlers)
        record = dict(execution.capabilities[0].records[0])

        self.assertEqual(record["before_predicted"], -0.5)
        self.assertEqual(record["before_actual"], -0.6)
        self.assertEqual(record["after"], -0.2)
        self.assertEqual(record["delta"], 0.3)
        self.assertEqual(record["unit"], "%ポイント")
        self.assertIn("what-if", record["prediction_type"])

    def test_changed_inputs_normalise_feature_and_component_modes(self) -> None:
        execution = execute_operation_plan(changes_plan(), self.handlers)
        records = [dict(item) for item in execution.capabilities[0].records]

        self.assertEqual(records[0]["feature"], "住宅")
        self.assertEqual(records[0]["requested_change"], 10.0)
        self.assertEqual(records[0]["requested_change_unit"], "%")
        self.assertEqual(records[0]["model_coefficient"], 0.4)
        self.assertEqual(records[0]["model_input_delta"], 0.5)
        self.assertEqual(records[0]["model_input_scale"], "標準化値")
        self.assertEqual(records[0]["reference_mean"], 18.0)
        self.assertAlmostEqual(records[0]["share_of_total"], 2 / 3)
        self.assertEqual(records[0]["prediction_delta"], 0.2)
        self.assertEqual(records[1]["component"], 1)
        self.assertEqual(records[1]["label"], "住環境")
        self.assertEqual(records[1]["requested_change_unit"], "偏差値")
        self.assertEqual(records[1]["model_coefficient"], 0.4)
        self.assertEqual(records[1]["model_input_delta"], 0.25)
        self.assertEqual(records[1]["model_input_scale"], "主成分得点")
        self.assertAlmostEqual(records[1]["share_of_total"], 1 / 3)
        self.assertEqual(records[1]["prediction_delta"], 0.1)

    def test_changed_inputs_return_only_the_bound_typed_scope(self) -> None:
        plan = OperationPlan(
            screen="simulation",
            region="水戸市",
            operations=(
                _target(),
                Operation(
                    action="select",
                    object="simulation_change",
                    values=("feature:住宅",),
                ),
                Operation(action="filter", object="simulation_change"),
            ),
        )

        execution = execute_operation_plan(plan, self.handlers)

        self.assertEqual(len(execution.capabilities[0].records), 1)
        self.assertEqual(execution.capabilities[0].records[0]["feature"], "住宅")

    def test_unknown_duplicate_and_mixed_change_scopes_fail_explicitly(self) -> None:
        scopes = (
            ("feature:所得",),
            ("feature:住宅", "feature:住宅"),
            ("scope:all", "feature:住宅"),
        )
        for scope in scopes:
            with self.subTest(scope=scope):
                plan = OperationPlan(
                    screen="simulation",
                    region="水戸市",
                    operations=(
                        _target(),
                        Operation(
                            action="select",
                            object="simulation_change",
                            values=scope,
                        ),
                        Operation(action="filter", object="simulation_change"),
                    ),
                )
                with self.assertRaises(PlanExecutionError) as raised:
                    execute_operation_plan(plan, self.handlers)
                self.assertEqual(raised.exception.code, "capability_failed")

    def test_prediction_delta_preserves_direction_and_prediction_contract(self) -> None:
        execution = execute_operation_plan(delta_plan(), self.handlers)
        record = dict(execution.capabilities[0].records[0])

        self.assertEqual(record["delta"], 0.3)
        self.assertEqual(record["direction"], "increase")
        self.assertIn("予測", record["prediction_type"])
        self.assertTrue(any("保証しない" in item for item in execution.capabilities[0].limitations))

    def test_next_candidates_rank_impact_coefficients_and_mark_changed_inputs(self) -> None:
        handlers = build_simulation_capability_handlers(self.source, impact_result())
        plan = OperationPlan(
            screen="simulation",
            region="水戸市",
            operations=(
                _target(),
                Operation(action="recommend_next", object="simulation_next_input", limit=3),
            ),
        )

        execution = execute_operation_plan(plan, handlers)
        records = [dict(item) for item in execution.capabilities[0].records]

        self.assertEqual(execution.capabilities[0].capability_name, "recommend_simulation_next_inputs")
        self.assertEqual([item["feature"] for item in records], ["所得", "住宅", "医療"])
        self.assertEqual([item["already_changed"] for item in records], [False, True, False])
        self.assertEqual([item["rank"] for item in records], [1, 2, 3])

    def test_next_candidate_handler_uses_a_defensive_impact_copy(self) -> None:
        impact = impact_result()
        handlers = build_simulation_capability_handlers(self.source, impact)
        impact["targets"]["人口増減率"]["contributions"]["values"][0] = 99.0
        plan = OperationPlan(
            screen="simulation",
            region="水戸市",
            operations=(
                _target(),
                Operation(action="recommend_next", object="simulation_next_input"),
            ),
        )

        execution = execute_operation_plan(plan, handlers)

        self.assertEqual(execution.capabilities[0].records[0]["coefficient"], -0.8)

    def test_missing_region_or_target_is_rejected_before_execution(self) -> None:
        plans = (
            before_after_plan().model_copy(update={"region": None}),
            OperationPlan(
                screen="simulation",
                region="水戸市",
                operations=(Operation(action="summarize", object="simulation_result"),),
            ),
        )
        for plan in plans:
            with self.subTest(plan=plan):
                validation = validate_operation_plan(plan)
                self.assertFalse(validation.valid)
                self.assertIn(
                    "missing_required_arguments",
                    [error.code for error in validation.errors],
                )

    def test_result_scope_mismatch_and_inconsistent_delta_fail_explicitly(self) -> None:
        with self.assertRaises(PlanExecutionError) as raised:
            execute_operation_plan(
                before_after_plan().model_copy(update={"region": "日立市"}),
                self.handlers,
            )
        self.assertEqual(raised.exception.code, "capability_failed")

        invalid = simulation_result()
        invalid["after"] = 99.0
        with self.assertRaisesRegex(ValueError, "after must equal"):
            build_simulation_capability_handlers(invalid)

    def test_handlers_do_not_mutate_source_result(self) -> None:
        before = copy.deepcopy(self.source)

        execute_operation_plan(changes_plan(), self.handlers)

        self.assertEqual(self.source, before)


if __name__ == "__main__":
    unittest.main()
