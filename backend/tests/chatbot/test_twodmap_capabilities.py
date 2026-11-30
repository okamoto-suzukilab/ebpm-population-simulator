from __future__ import annotations

import copy
import math
import unittest

import pandas as pd

from app.services.analysis.twodmap import build_twodmap_dataset
from app.services.chatbot.planner.execution import PlanExecutionError, execute_operation_plan
from app.services.chatbot.planner.models import Operation, OperationPlan
from app.services.chatbot.planner.twodmap_capabilities import (
    X_UNIT,
    Y_UNIT,
    build_twodmap_capability_handlers,
)
from app.services.chatbot.planner.validation import validate_operation_plan


def _dataset() -> dict:
    return {
        "region": "水戸市",
        "target": "人口増減率",
        "points": [
            {
                "name": "住宅",
                "x": 1.2,
                "y": 0.3,
                "quadrant": "強み×機会",
                "dominant_pc": 1,
            },
            {
                "name": "所得",
                "x": -0.5,
                "y": 0.2,
                "quadrant": "弱み×機会",
                "dominant_pc": 2,
            },
        ],
    }


class TwoDMapCapabilitiesTest(unittest.TestCase):
    def test_axis_summary_binds_region_and_target(self) -> None:
        plan = OperationPlan(
            screen="twodmap",
            region="水戸市",
            operations=(
                Operation(action="select", object="target", values=("人口増減率",)),
                Operation(action="summarize", object="twodmap_axes"),
            ),
        )

        validation = validate_operation_plan(plan)
        execution = execute_operation_plan(plan, build_twodmap_capability_handlers(_dataset()))

        self.assertTrue(validation.valid)
        self.assertEqual(validation.capability_names, ("get_twodmap_axis_summary",))
        self.assertEqual(dict(validation.invocations[0].arguments), {
            "region": "水戸市",
            "target": "人口増減率",
        })
        record = execution.capabilities[0].records[0]
        self.assertEqual(record["x_unit"], X_UNIT)
        self.assertEqual(record["y_unit"], Y_UNIT)
        self.assertEqual(record["boundary"], 0.0)

    def test_quadrant_returns_only_matching_points_without_mutation(self) -> None:
        dataset = _dataset()
        original = copy.deepcopy(dataset)
        plan = OperationPlan(
            screen="twodmap",
            region="水戸市",
            operations=(
                Operation(action="select", object="target", values=("人口増減率",)),
                Operation(action="select", object="quadrant", values=("弱み×機会",)),
                Operation(action="filter", object="quadrant"),
            ),
        )

        execution = execute_operation_plan(plan, build_twodmap_capability_handlers(dataset))

        self.assertEqual(dataset, original)
        self.assertEqual(len(execution.capabilities[0].records), 1)
        self.assertEqual(execution.capabilities[0].records[0]["feature"], "所得")

    def test_feature_position_preserves_coordinates_and_quadrant(self) -> None:
        plan = OperationPlan(
            screen="twodmap",
            region="水戸市",
            operations=(
                Operation(action="select", object="target", values=("人口増減率",)),
                Operation(action="select", object="feature", values=("住宅",)),
                Operation(
                    action="explain",
                    object="feature",
                    aspects=("coordinates", "quadrant", "dominant_component"),
                ),
            ),
        )

        execution = execute_operation_plan(plan, build_twodmap_capability_handlers(_dataset()))

        record = execution.capabilities[0].records[0]
        self.assertEqual((record["x"], record["y"]), (1.2, 0.3))
        self.assertEqual(record["quadrant"], "強み×機会")
        self.assertEqual(record["dominant_component"], 1)

    def test_missing_region_is_a_validation_error(self) -> None:
        plan = OperationPlan(
            screen="twodmap",
            operations=(
                Operation(action="select", object="target", values=("人口増減率",)),
                Operation(action="summarize", object="twodmap_axes"),
            ),
        )

        validation = validate_operation_plan(plan)

        self.assertFalse(validation.valid)
        self.assertTrue(any(error.code == "missing_required_arguments" for error in validation.errors))

    def test_rejects_duplicate_feature_names(self) -> None:
        dataset = _dataset()
        dataset["points"].append(copy.deepcopy(dataset["points"][0]))
        with self.assertRaisesRegex(ValueError, "unique"):
            build_twodmap_capability_handlers(dataset)

    def test_rejects_non_finite_coordinate(self) -> None:
        dataset = _dataset()
        dataset["points"][0]["x"] = math.nan
        with self.assertRaisesRegex(ValueError, "finite"):
            build_twodmap_capability_handlers(dataset)

    def test_rejects_quadrant_that_disagrees_with_coordinates(self) -> None:
        dataset = _dataset()
        dataset["points"][0]["quadrant"] = "弱み×脅威"
        with self.assertRaisesRegex(ValueError, "does not match"):
            build_twodmap_capability_handlers(dataset)

    def test_zero_variance_feature_fails_explicitly_at_execution(self) -> None:
        dataset = _dataset()
        dataset["points"][0]["x"] = None
        dataset["points"][0]["quadrant"] = None
        plan = OperationPlan(
            screen="twodmap",
            region="水戸市",
            operations=(
                Operation(action="select", object="target", values=("人口増減率",)),
                Operation(action="select", object="feature", values=("住宅",)),
                Operation(action="explain", object="feature", aspects=("coordinates",)),
            ),
        )

        with self.assertRaises(PlanExecutionError) as raised:
            execute_operation_plan(plan, build_twodmap_capability_handlers(dataset))

        self.assertEqual(raised.exception.code, "capability_failed")
        self.assertIn("標準偏差0", str(raised.exception.__cause__))

    def test_duplicate_region_uses_the_first_row(self) -> None:
        dataframe = pd.DataFrame({
            "市町村": ["水戸市", "水戸市", "日立市", "つくば市"],
            "住宅": [20.0, 100.0, 10.0, 0.0],
        })
        impact = {
            "n_components": 1,
            "derived_contributions": {
                "人口増減率": {"labels": ["住宅"], "values": [0.3]},
            },
        }

        dataset = build_twodmap_dataset(impact, dataframe, "水戸市")

        self.assertAlmostEqual(dataset["points"][0]["x"], 1.2247448714)

    def test_unknown_region_is_rejected(self) -> None:
        dataframe = pd.DataFrame({"市町村": ["水戸市"], "住宅": [20.0]})
        impact = {
            "n_components": 1,
            "derived_contributions": {
                "人口増減率": {"labels": ["住宅"], "values": [0.3]},
            },
        }

        with self.assertRaisesRegex(ValueError, "見つかりません"):
            build_twodmap_dataset(impact, dataframe, "存在しない市")


if __name__ == "__main__":
    unittest.main()
