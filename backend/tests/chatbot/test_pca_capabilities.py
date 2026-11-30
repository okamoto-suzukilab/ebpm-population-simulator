from __future__ import annotations

import copy
import unittest

import pandas as pd

from app.services.analysis.pca import run_pca
from app.services.chatbot.planner import (
    DEFAULT_CAPABILITY_REGISTRY,
    Operation,
    OperationPlan,
    PlanExecutionError,
    PlannerScreen,
    build_pca_capability_handlers,
    execute_operation_plan,
)
from app.services.chatbot.planner.pca_knowledge import PCA_KNOWLEDGE_ASPECTS


def _pca_result() -> dict:
    return {
        "regions": ["水戸市", "つくば市", "日立市"],
        "columns": ["人口", "住宅", "所得"],
        "scores": [[2.0, -1.0], [0.0, 0.0], [-2.0, 1.0]],
        "components": [[0.5, -0.2, 0.3], [-0.1, 0.7, 0.2]],
        "explained_variance_ratio": [0.6, 0.3],
        "cumulative_explained_variance": [0.6, 0.9],
        "n_samples": 3,
        "n_features": 3,
    }


class PcaCapabilityHandlersTest(unittest.TestCase):
    def setUp(self) -> None:
        self.result = _pca_result()
        self.handlers = build_pca_capability_handlers(
            self.result,
            selected_count=2,
            labels={"PC1": "都市性"},
        )

    def test_executes_screen_summary(self) -> None:
        execution = execute_operation_plan(
            OperationPlan(
                screen="pca",
                operations=(
                    Operation(action="select", object="pca_screen", values=("current",)),
                ),
            ),
            self.handlers,
        )

        record = dict(execution.capabilities[0].records[0])
        self.assertEqual(record["n_samples"], 3)
        self.assertEqual(record["n_features"], 3)
        self.assertEqual(record["n_components"], 2)
        self.assertTrue(all("因果関係" in caution or "符号" in caution for caution in record["cautions"]))

    def test_explains_why_variables_appear_in_multiple_components(self) -> None:
        execution = execute_operation_plan(
            OperationPlan(
                screen="pca",
                operations=(
                    Operation(
                        action="explain",
                        object="pca_variables",
                        aspects=("variable_overlap",),
                    ),
                ),
            ),
            self.handlers,
        )

        self.assertEqual(
            execution.capabilities[0].capability_name,
            "get_pca_interpretation_guidance",
        )
        record = dict(execution.capabilities[0].records[0])
        self.assertIn("同じ元変数全体", record["explanation"])
        self.assertTrue(any("混合比率" in item for item in record["checkpoints"]))

    def test_explains_variance_ratio_without_component_argument(self) -> None:
        execution = execute_operation_plan(
            OperationPlan(
                screen="pca",
                operations=(
                    Operation(
                        action="explain",
                        object="pca_method",
                        aspects=("variance_ratio_definition",),
                    ),
                ),
            ),
            self.handlers,
        )

        record = dict(execution.capabilities[0].records[0])
        self.assertEqual(record["topic"], "主成分分析の寄与率")
        self.assertIn("全体のばらつき", record["explanation"])
        self.assertNotIn("component", execution.capabilities[0].arguments)

    def test_separates_labeling_guidance_from_overlapping_variables(self) -> None:
        topics = []
        for aspect in ("labeling_guidance", "general_interpretation", "variable_overlap"):
            execution = execute_operation_plan(
                OperationPlan(
                    screen="pca",
                    operations=(
                        Operation(action="explain", object="pca_method", aspects=(aspect,)),
                    ),
                ),
                self.handlers,
            )
            topics.append(execution.capabilities[0].records[0]["topic"])

        self.assertEqual(
            topics,
            ["主成分ラベルの付け方", "PCA結果全体の読み方", "同じ元変数が複数の主成分に現れる理由"],
        )

    def test_every_general_knowledge_aspect_is_executable(self) -> None:
        for aspect in PCA_KNOWLEDGE_ASPECTS:
            with self.subTest(aspect=aspect):
                execution = execute_operation_plan(
                    OperationPlan(
                        screen="pca",
                        operations=(
                            Operation(
                                action="explain",
                                object="pca_method",
                                aspects=(aspect,),
                            ),
                        ),
                    ),
                    self.handlers,
                )
                record = execution.capabilities[0].records[0]
                self.assertEqual(set(record), {"topic", "explanation", "checkpoints"})

    def test_executes_component_details_and_top_features(self) -> None:
        execution = execute_operation_plan(
            OperationPlan(
                screen="pca",
                operations=(
                    Operation(action="select", object="pca_component", values=(1,)),
                    Operation(action="rank", metric="mixing_ratio", limit=2),
                    Operation(action="explain", aspects=("meaning",)),
                ),
            ),
            self.handlers,
        )

        by_name = {item.capability_name: item for item in execution.capabilities}
        details = dict(by_name["get_pca_component_details"].records[0])
        features = [dict(item) for item in by_name["get_pca_top_features"].records]
        self.assertEqual(details, {
            "component": 1,
            "label": "都市性",
            "variance_ratio": 0.6,
            "cumulative_variance": 0.6,
        })
        self.assertEqual([item["feature"] for item in features], ["人口", "所得"])
        self.assertEqual([item["rank"] for item in features], [1, 2])

    def test_compares_multiple_component_details(self) -> None:
        execution = execute_operation_plan(
            OperationPlan(
                screen="pca",
                operations=(
                    Operation(action="select", object="pca_component", values=(1, 2)),
                    Operation(action="compare", object="pca_component", values=(1, 2)),
                ),
            ),
            self.handlers,
        )

        self.assertEqual(
            [item.capability_name for item in execution.capabilities],
            ["get_pca_component_details"],
        )
        records = [dict(item) for item in execution.capabilities[0].records]
        self.assertEqual([item["component"] for item in records], [1, 2])
        self.assertEqual([item["variance_ratio"] for item in records], [0.6, 0.3])

    def test_ranks_top_features_by_absolute_mixing_ratio(self) -> None:
        result = _pca_result()
        result["components"][0] = [0.5, -0.8, 0.3]
        handlers = build_pca_capability_handlers(result, selected_count=1)

        execution = execute_operation_plan(
            OperationPlan(
                screen="pca",
                operations=(
                    Operation(action="select", object="pca_component", values=(1,)),
                    Operation(action="rank", metric="mixing_ratio", limit=2),
                ),
            ),
            handlers,
        )

        features = [dict(item) for item in execution.capabilities[0].records]
        self.assertEqual([item["feature"] for item in features], ["住宅", "人口"])
        self.assertEqual([item["mixing_ratio"] for item in features], [-0.8, 0.5])

    def test_executes_selected_region_score(self) -> None:
        execution = execute_operation_plan(
            OperationPlan(
                screen="pca",
                region="水戸市",
                operations=(
                    Operation(action="select", object="region", values=("水戸市",)),
                    Operation(action="select", object="pca_component", values=(1,)),
                    Operation(action="explain", aspects=("score",)),
                ),
            ),
            self.handlers,
        )

        self.assertEqual(
            [item.capability_name for item in execution.capabilities],
            ["get_pca_region_scores"],
        )
        record = dict(execution.capabilities[0].records[0])
        self.assertEqual(record["region"], "水戸市")
        self.assertEqual(record["component"], 1)
        self.assertAlmostEqual(record["deviation_score"], 62.2474487139)

    def test_executes_component_count_guidance(self) -> None:
        execution = execute_operation_plan(
            OperationPlan(
                screen="pca",
                operations=(
                    Operation(action="aggregate", metric="cumulative_variance"),
                ),
            ),
            self.handlers,
        )

        self.assertEqual(
            dict(execution.capabilities[0].records[0]),
            {
                "selected_count": 2,
                "threshold_70_count": 2,
                "threshold_80_count": 2,
            },
        )

    def test_returns_next_analysis_guidance(self) -> None:
        execution = execute_operation_plan(
            OperationPlan(
                screen="pca",
                operations=(Operation(action="recommend_next"),),
            ),
            self.handlers,
        )

        record = dict(execution.capabilities[0].records[0])
        self.assertEqual(execution.capabilities[0].capability_name, "get_pca_next_step_guidance")
        self.assertEqual(record["next_screen"], "impact")
        self.assertIn("重回帰分析", record["reason"])
        self.assertIn("分析する目的変数", record["prerequisites"])

    def test_returns_explicit_clarification_candidates(self) -> None:
        execution = execute_operation_plan(
            OperationPlan(
                screen="pca",
                operations=(Operation(action="clarify"),),
            ),
            self.handlers,
        )

        record = dict(execution.capabilities[0].records[0])
        self.assertEqual(record["question"], "PCA結果のどの内容を確認しますか？")
        self.assertEqual(len(record["candidates"]), 3)

    def test_registers_handler_for_every_pca_capability(self) -> None:
        expected = {
            capability.name
            for capability in DEFAULT_CAPABILITY_REGISTRY.for_screen(PlannerScreen.PCA)
        }

        self.assertEqual(set(self.handlers), expected)

    def test_handlers_use_defensive_copy_of_pca_inputs(self) -> None:
        original = copy.deepcopy(self.result)
        self.result["components"][0][0] = 999.0

        execution = execute_operation_plan(
            OperationPlan(
                screen="pca",
                operations=(
                    Operation(action="select", object="pca_component", values=(1,)),
                    Operation(action="rank", metric="mixing_ratio", limit=1),
                ),
            ),
            self.handlers,
        )

        record = dict(execution.capabilities[0].records[0])
        self.assertEqual(record["mixing_ratio"], original["components"][0][0])

    def test_accepts_duplicate_region_names(self) -> None:
        result = _pca_result()
        result["regions"][1] = result["regions"][0]
        handlers = build_pca_capability_handlers(result, selected_count=1)

        execution = execute_operation_plan(
            OperationPlan(
                screen="pca",
                region="水戸市",
                operations=(
                    Operation(action="select", object="region", values=("水戸市",)),
                    Operation(action="select", object="pca_component", values=(1,)),
                    Operation(action="explain", aspects=("score",)),
                ),
            ),
            handlers,
        )

        record = dict(execution.capabilities[0].records[0])
        self.assertAlmostEqual(record["deviation_score"], 62.2474487139)

    def test_normalizes_region_whitespace(self) -> None:
        result = _pca_result()
        result["regions"][0] = "  水戸市  "
        handlers = build_pca_capability_handlers(result, selected_count=1)

        execution = execute_operation_plan(
            OperationPlan(
                screen="pca",
                region="水戸市",
                operations=(
                    Operation(action="select", object="region", values=("水戸市",)),
                    Operation(action="select", object="pca_component", values=(1,)),
                    Operation(action="explain", aspects=("score",)),
                ),
            ),
            handlers,
        )

        record = dict(execution.capabilities[0].records[0])
        self.assertEqual(record["region"], "水戸市")
        self.assertAlmostEqual(record["deviation_score"], 62.2474487139)

    def test_rejects_unknown_region(self) -> None:
        plan = OperationPlan(
            screen="pca",
            region="存在しない市",
            operations=(
                Operation(action="select", object="region", values=("存在しない市",)),
                Operation(action="select", object="pca_component", values=(1,)),
                Operation(action="explain", aspects=("score",)),
            ),
        )

        with self.assertRaises(PlanExecutionError) as raised:
            execute_operation_plan(plan, self.handlers)

        self.assertEqual(raised.exception.code, "capability_failed")
        self.assertEqual(raised.exception.capability_name, "get_pca_region_scores")
        self.assertIn("見つかりません", str(raised.exception.__cause__))

    def test_returns_neutral_deviation_for_zero_variance_scores(self) -> None:
        result = _pca_result()
        for row in result["scores"]:
            row[0] = 1.0
        handlers = build_pca_capability_handlers(result, selected_count=1)

        execution = execute_operation_plan(
            OperationPlan(
                screen="pca",
                region="水戸市",
                operations=(
                    Operation(action="select", object="region", values=("水戸市",)),
                    Operation(action="select", object="pca_component", values=(1,)),
                    Operation(action="explain", aspects=("score",)),
                ),
            ),
            handlers,
        )

        record = dict(execution.capabilities[0].records[0])
        self.assertEqual(record["deviation_score"], 50.0)

    def test_rejects_component_beyond_selected_count(self) -> None:
        handlers = build_pca_capability_handlers(
            _pca_result(),
            selected_count=1,
        )
        plan = OperationPlan(
            screen="pca",
            operations=(
                Operation(action="select", object="pca_component", values=(2,)),
            ),
        )

        with self.assertRaises(PlanExecutionError) as raised:
            execute_operation_plan(plan, handlers)

        self.assertEqual(raised.exception.code, "capability_failed")
        self.assertEqual(raised.exception.capability_name, "get_pca_component_details")
        self.assertEqual(str(raised.exception.__cause__), "component exceeds selected_count")

    def test_accepts_actual_run_pca_output(self) -> None:
        pca_result = run_pca(
            pd.DataFrame(
                {
                    "市町村": ["水戸市", "つくば市", "日立市", "土浦市"],
                    "人口": [10, 30, 20, 25],
                    "住宅": [4, 9, 5, 7],
                    "所得": [3, 8, 4, 6],
                }
            )
        )
        handlers = build_pca_capability_handlers(
            pca_result,
            selected_count=2,
        )

        execution = execute_operation_plan(
            OperationPlan(
                screen="pca",
                operations=(
                    Operation(action="select", object="pca_screen", values=("current",)),
                ),
            ),
            handlers,
        )

        self.assertEqual(
            dict(execution.capabilities[0].records[0]),
            {
                "n_samples": 4,
                "n_features": 3,
                "n_components": 2,
                "cautions": (
                    "PCAは相関構造を要約する探索的分析であり、因果関係を示さない。",
                    "主成分の符号は反転する場合がある。",
                ),
            },
        )

    def test_rejects_non_finite_or_misaligned_pca_result(self) -> None:
        invalid = _pca_result()
        invalid["components"][0][0] = float("nan")
        with self.assertRaisesRegex(ValueError, "finite"):
            build_pca_capability_handlers(invalid)

        invalid = _pca_result()
        invalid["components"][0].pop()
        with self.assertRaisesRegex(ValueError, "matching lengths"):
            build_pca_capability_handlers(invalid)

        invalid = _pca_result()
        for row in invalid["scores"]:
            row.append(0.0)
        with self.assertRaisesRegex(ValueError, "same length"):
            build_pca_capability_handlers(invalid)

    def test_rejects_invalid_cumulative_explained_variance(self) -> None:
        invalid = _pca_result()
        invalid["cumulative_explained_variance"] = [0.6, 0.5]
        with self.assertRaisesRegex(ValueError, "non-decreasing"):
            build_pca_capability_handlers(invalid)

        invalid = _pca_result()
        invalid["explained_variance_ratio"] = [0.4, 0.2]
        invalid["cumulative_explained_variance"] = [0.4, 0.6]
        with self.assertRaisesRegex(ValueError, "reach 0.8"):
            build_pca_capability_handlers(invalid)


if __name__ == "__main__":
    unittest.main()
