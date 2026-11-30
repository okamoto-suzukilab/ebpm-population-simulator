from __future__ import annotations

import math
import unittest

import pandas as pd

from app.services.analysis.overview import (
    build_cause_features,
    build_feature_ranking_from_sheets,
    build_migration_overview,
    build_population_pyramid,
    build_region_overview,
)
from app.services.chatbot.planner.capabilities import DEFAULT_CAPABILITY_REGISTRY
from app.services.chatbot.planner.execution import execute_operation_plan
from app.services.chatbot.planner.facts import build_capability_fact_pack
from app.services.chatbot.planner.models import Operation, OperationPlan, PlannerScreen
from app.services.chatbot.planner.overview_capabilities import (
    build_cause_feature_records,
    build_feature_ranking_records,
    build_migration_records,
    build_overview_capability_handlers,
    build_pyramid_records,
)
from evals.chatbot.run_overview_evaluation import FIXED_OVERVIEW_SHEET_NAMES, fixed_overview_dataframe


OVERVIEW_CAPABILITY_NAMES = {
    "get_overview_metric_summary",
    "get_overview_region_metric",
    "get_overview_compare_diff",
    "get_overview_available_analyses",
    "get_overview_migration",
    "get_overview_next_analysis",
    "get_overview_population_pyramid",
    "get_overview_cause_features",
    "get_overview_feature_ranking",
}


def _handlers(dataframe: pd.DataFrame | None = None, *, sheet_names=FIXED_OVERVIEW_SHEET_NAMES,
              is_pca_ready: bool = False, is_impact_ready: bool = False,
              migration_sheet: pd.DataFrame | None = None,
              cause_dataframe: pd.DataFrame | None = None, pyramid_sheet: pd.DataFrame | None = None):
    return build_overview_capability_handlers(
        fixed_overview_dataframe() if dataframe is None else dataframe,
        sheet_names=sheet_names,
        is_pca_ready=is_pca_ready,
        is_impact_ready=is_impact_ready,
        migration_sheet=migration_sheet,
        cause_dataframe=cause_dataframe,
        pyramid_sheet=pyramid_sheet,
    )


def _overview_plan(*operations: Operation) -> OperationPlan:
    return OperationPlan(
        screen=PlannerScreen.OVERVIEW,
        region="水戸市",
        operations=operations,
        knowledge_types=("analysis_result",),
    )


class OverviewCapabilityContractTest(unittest.TestCase):
    def test_registry_registers_exactly_nine_read_only_overview_capabilities(self) -> None:
        names = {spec.name for spec in DEFAULT_CAPABILITY_REGISTRY.for_screen(PlannerScreen.OVERVIEW)}

        self.assertEqual(names, OVERVIEW_CAPABILITY_NAMES)

    def test_every_rate_field_name_ends_with_ratio(self) -> None:
        rate_prefixes = ("selected_value", "mean_value", "diff_from_mean", "compare_value", "diff_vs_compare")

        for spec in DEFAULT_CAPABILITY_REGISTRY.for_screen(PlannerScreen.OVERVIEW):
            for field in spec.output_fields:
                if field.startswith(rate_prefixes):
                    with self.subTest(capability=spec.name, field=field):
                        self.assertTrue(field.endswith("_ratio"))

    def test_region_metric_record_matches_build_region_overview(self) -> None:
        dataframe = fixed_overview_dataframe()
        expected = next(
            item for item in build_region_overview(dataframe, "水戸市")["metrics"]
            if item["metric"] == "人口増減率"
        )

        records = _handlers(dataframe)["get_overview_region_metric"]({"region": "水戸市", "metric": "人口増減率"})

        self.assertEqual(len(records), 1)
        record = records[0]
        self.assertAlmostEqual(record["selected_value_ratio"], expected["selected_value"])
        self.assertAlmostEqual(record["mean_value_ratio"], expected["mean"])
        self.assertAlmostEqual(record["diff_from_mean_ratio"], expected["diff_from_mean"])
        self.assertAlmostEqual(record["deviation_score"], expected["deviation_score"])
        self.assertEqual(record["rank"], 2)
        self.assertEqual(record["region_count"], 4)

    def test_summary_excludes_metric_with_missing_selected_value(self) -> None:
        dataframe = fixed_overview_dataframe().astype({"死亡数": float})
        dataframe.loc[dataframe["市町村"] == "水戸市", "死亡数"] = float("nan")

        records = _handlers(dataframe)["get_overview_metric_summary"]({"region": "水戸市"})

        metrics = [record["metric"] for record in records]
        self.assertNotIn("死亡率", metrics)
        self.assertEqual(len(metrics), 6)

    def test_summary_excludes_non_finite_values_without_raising(self) -> None:
        dataframe = fixed_overview_dataframe()
        # pandas 3 は int64 列への inf 代入を TypeError にするので、先に float へ変える。
        dataframe["転入数"] = dataframe["転入数"].astype(float)
        dataframe.loc[dataframe["市町村"] == "日立市", "転入数"] = float("inf")

        records = _handlers(dataframe)["get_overview_metric_summary"]({"region": "水戸市"})

        self.assertNotIn("転入率", [record["metric"] for record in records])
        self.assertEqual(len(records), 6)
        for record in records:
            for field, value in record.items():
                if isinstance(value, float):
                    with self.subTest(metric=record["metric"], field=field):
                        self.assertTrue(math.isfinite(value))

    def test_compare_diff_accepts_metric_tuple_and_returns_one_record_per_metric(self) -> None:
        records = _handlers()["get_overview_compare_diff"]({
            "region": "水戸市",
            "compare_region": "日立市",
            "metric": ("人口増減率", "出生率"),
        })

        self.assertEqual([record["metric"] for record in records], ["人口増減率", "出生率"])
        self.assertTrue(all(record["compare_region"] == "日立市" for record in records))

    def test_available_analyses_reports_sheet_presence_and_ranking_requires_cause_sheets(self) -> None:
        panels = _handlers(sheet_names=("人口関係データ",))["get_overview_available_analyses"]({"region": "水戸市"})

        availability = {panel["panel"]: panel["available"] for panel in panels}
        self.assertTrue(availability["指標一覧・偏差値レーダー"])
        self.assertFalse(availability["想定される原因"])
        self.assertFalse(availability["指標ランキング"])
        self.assertFalse(availability["人口ピラミッド"])
        self.assertFalse(availability["県外転出状況"])
        self.assertTrue(all("Overview" not in panel["screen_location"] for panel in panels))

    def test_next_analysis_follows_pca_and_impact_state(self) -> None:
        cases = (
            (False, False, "主成分分析"),
            (True, False, "重回帰分析"),
            (True, True, "4象限分析"),
        )

        for is_pca_ready, is_impact_ready, next_screen in cases:
            with self.subTest(next_screen=next_screen):
                recommendation = _handlers(
                    is_pca_ready=is_pca_ready, is_impact_ready=is_impact_ready
                )["get_overview_next_analysis"]({"region": "水戸市"})

                self.assertEqual(recommendation["next_screen"], next_screen)
                self.assertEqual(recommendation["reason_metric"], "死亡率")

    def test_handlers_do_not_mutate_dataframe(self) -> None:
        dataframe = fixed_overview_dataframe()
        original = dataframe.copy(deep=True)
        handlers = _handlers(dataframe)

        handlers["get_overview_metric_summary"]({"region": "水戸市"})
        handlers["get_overview_compare_diff"]({"region": "水戸市", "compare_region": "日立市", "metric": "人口増減率"})
        handlers["get_overview_available_analyses"]({"region": "水戸市"})
        handlers["get_overview_next_analysis"]({"region": "水戸市"})

        pd.testing.assert_frame_equal(dataframe, original)

    def test_execution_output_matches_registered_output_fields(self) -> None:
        plans = {
            "get_overview_metric_summary": _overview_plan(
                Operation(action="summarize", object="overview_metrics"),
            ),
            "get_overview_region_metric": _overview_plan(
                Operation(action="select", object="metric", values=("人口増減率",)),
                Operation(action="explain", object="metric", aspects=("value", "rank")),
            ),
            "get_overview_compare_diff": _overview_plan(
                Operation(action="select", object="metric", values=("人口増減率",)),
                Operation(action="select", object="compare_region", values=("日立市",)),
                Operation(action="compare", values=("水戸市", "日立市")),
            ),
            "get_overview_available_analyses": _overview_plan(
                Operation(action="summarize", object="overview_panels"),
            ),
            "get_overview_next_analysis": _overview_plan(
                Operation(action="recommend_next", object="overview_next_analysis"),
            ),
        }

        for capability_name, plan in plans.items():
            with self.subTest(capability=capability_name):
                execution = execute_operation_plan(plan, _handlers())

                self.assertEqual(
                    tuple(item.capability_name for item in execution.capabilities), (capability_name,)
                )
                self.assertTrue(execution.capabilities[0].records)

    def test_overview_fact_ids_use_overview_namespace(self) -> None:
        execution = execute_operation_plan(
            _overview_plan(Operation(action="summarize", object="overview_metrics")), _handlers()
        )

        fact_pack = build_capability_fact_pack(execution, context_version="overview-test")

        self.assertTrue(fact_pack.facts)
        self.assertTrue(all(fact.fact_id.startswith("overview:") for fact in fact_pack.facts))


def _migration_sheet() -> pd.DataFrame:
    # 実データと同じ全角の「～」の列名にする。日立市と土浦市は全年代転出率が同じ（0.02）。
    return pd.DataFrame({
        "茨城県": ["水戸市", "日立市", "つくば市", "土浦市"],
        "人口": [200000, 100000, 250000, 150000],
        "全年代男女転出数": [6000, 2000, 7500, 3000],
        "15～39才男性転出数": [2200, 1100, 3000, 1400],
        "15～39才女性転出数": [1800, 400, 2000, 1000],
        "15～39才男女転出数": [4000, 1500, 5000, 2400],
    })


class OverviewMigrationCapabilityTest(unittest.TestCase):
    def test_selected_record_matches_the_screen_values(self) -> None:
        sheet = _migration_sheet()
        screen = build_migration_overview(sheet, "水戸市")["selected"]

        [record] = build_migration_records(sheet, "水戸市")

        self.assertEqual(record["role"], "選択地域")
        self.assertEqual(record["population"], screen["population"])
        self.assertEqual(record["total_outflow_rate_ratio"], screen["total_migration_rate"])
        self.assertEqual(record["young_outflow_rate_ratio"], screen["young_migration_rate"])
        self.assertEqual(record["young_outflow_male_share_ratio"], screen["male_ratio"])
        self.assertEqual(record["young_outflow_female_share_ratio"], screen["female_ratio"])
        self.assertEqual(record["total_outflow_rate_rank"], screen["total_rank"])
        self.assertEqual(record["young_outflow_rate_rank"], screen["young_rank"])
        self.assertEqual(record["region_count"], screen["total_count"])

    def test_counts_rates_and_means(self) -> None:
        [record] = build_migration_records(_migration_sheet(), "水戸市")

        self.assertEqual(record["total_outflow_count"], 6000)
        self.assertEqual(record["young_outflow_count"], 4000)
        self.assertEqual(record["young_male_outflow_count"], 2200)
        self.assertEqual(record["young_female_outflow_count"], 1800)
        self.assertAlmostEqual(record["total_outflow_rate_ratio"], 0.03)
        self.assertAlmostEqual(record["young_male_outflow_rate_ratio"], 0.011)
        self.assertAlmostEqual(record["young_female_outflow_rate_ratio"], 0.009)
        self.assertAlmostEqual(record["mean_total_outflow_rate_ratio"], (0.03 + 0.02 + 0.03 + 0.02) / 4)
        self.assertAlmostEqual(record["mean_young_outflow_rate_ratio"], (0.02 + 0.015 + 0.02 + 0.016) / 4)

    def test_ties_share_the_smallest_rank_like_the_screen(self) -> None:
        sheet = _migration_sheet()

        [hitachi] = build_migration_records(sheet, "日立市")
        [tsuchiura] = build_migration_records(sheet, "土浦市")

        self.assertEqual(hitachi["total_outflow_rate_rank"], 3)
        self.assertEqual(tsuchiura["total_outflow_rate_rank"], 3)
        self.assertEqual(hitachi["total_outflow_rate_rank"], build_migration_overview(sheet, "日立市")["selected"]["total_rank"])

    def test_compare_region_is_returned_after_the_selected_region(self) -> None:
        records = build_migration_records(_migration_sheet(), "水戸市", "日立市")

        self.assertEqual([(item["region"], item["role"]) for item in records], [("水戸市", "選択地域"), ("日立市", "比較地域")])
        self.assertEqual({item["screen_location"] for item in records}, {"現状把握タブ / 最下部「県外転出状況 - 水戸市」"})

    def test_unknown_region_is_rejected(self) -> None:
        with self.assertRaisesRegex(ValueError, "笠間市 が県外転出状況シートに見つかりません"):
            build_migration_records(_migration_sheet(), "水戸市", "笠間市")

    def test_handler_output_matches_registered_output_fields(self) -> None:
        spec = DEFAULT_CAPABILITY_REGISTRY.get("get_overview_migration")
        handler = _handlers(migration_sheet=_migration_sheet())["get_overview_migration"]

        records = handler({"region": "水戸市", "compare_region": "日立市"})

        self.assertEqual(len(records), 2)
        for record in records:
            self.assertEqual(tuple(record), spec.output_fields)

    def test_handler_requires_the_migration_sheet(self) -> None:
        handler = _handlers()["get_overview_migration"]

        with self.assertRaisesRegex(ValueError, "「県外転出状況」シートが読み込まれていません"):
            handler({"region": "水戸市"})

    def test_handler_does_not_mutate_the_migration_sheet(self) -> None:
        sheet = _migration_sheet()
        original = sheet.copy(deep=True)

        _handlers(migration_sheet=sheet)["get_overview_migration"]({"region": "水戸市"})

        pd.testing.assert_frame_equal(sheet, original)


def _pyramid_sheet() -> pd.DataFrame:
    # 0〜6歳の2地域。水戸市は男性 10+11+…+16=91、女性 20+21+…+26=161。
    rows = []
    for region, offset in (("水戸市", 0), ("日立市", 100)):
        for age in range(7):
            rows.append({"茨城県": region, "性別": "男", "年齢層": age, "人口": 10 + age + offset})
            rows.append({"茨城県": region, "性別": "女", "年齢層": age, "人口": 20 + age + offset})
    return pd.DataFrame(rows)


def _cause_dataframe() -> pd.DataFrame:
    return pd.DataFrame({
        "市町村": ["水戸市", "日立市", "つくば市", "土浦市"],
        "財政力指数": [0.8, 0.6, 1.0, 0.6],
        "一般診療所数（10万人当たり）": [90.0, 50.0, 80.0, 40.0],
        "定数列": [1.0, 1.0, 1.0, 1.0],
    })


class OverviewPopulationPyramidCapabilityTest(unittest.TestCase):
    def test_totals_and_shares_follow_the_screen_values(self) -> None:
        sheet = _pyramid_sheet()
        screen = build_population_pyramid(sheet, "水戸市")["data"]

        records = build_pyramid_records(sheet, "水戸市")

        total = records[0]
        self.assertEqual((total["grouping"], total["age_group"]), ("総数", "総数"))
        self.assertEqual(total["male_population"], sum(item["male"] for item in screen))
        self.assertEqual(total["female_population"], -sum(item["female"] for item in screen))
        self.assertEqual(total["total_population"], 252)
        self.assertAlmostEqual(total["male_share_ratio"], 91 / 252)
        self.assertAlmostEqual(total["total_share_ratio"], 1.0)

    def test_five_year_bands_and_broad_age_groups(self) -> None:
        records = build_pyramid_records(_pyramid_sheet(), "水戸市")

        broad = [r for r in records if r["grouping"] == "年齢3区分"]
        self.assertEqual([r["age_group"] for r in broad], ["0〜14歳", "15〜64歳", "65歳以上"])
        self.assertEqual(broad[0]["total_population"], 252)
        bands = [r for r in records if r["grouping"] == "5歳階級"]
        self.assertEqual([r["age_group"] for r in bands], ["0〜4歳", "5〜6歳"])
        self.assertEqual(bands[1]["male_population"], 15 + 16)
        self.assertEqual(bands[1]["female_population"], 25 + 26)
        self.assertAlmostEqual(bands[1]["total_share_ratio"], (15 + 16 + 25 + 26) / 252)

    def test_single_year_grouping_returns_each_age_like_the_screen_bars(self) -> None:
        records = build_pyramid_records(_pyramid_sheet(), "日立市", "各歳")

        single = [r for r in records if r["grouping"] == "各歳"]
        self.assertEqual([r["age_group"] for r in single], [f"{age}歳" for age in range(7)])
        self.assertEqual((single[3]["male_population"], single[3]["female_population"]), (113, 123))

    def test_unknown_grouping_is_rejected(self) -> None:
        with self.assertRaisesRegex(ValueError, "grouping"):
            build_pyramid_records(_pyramid_sheet(), "水戸市", "10歳階級")

    def test_handler_output_matches_registered_output_fields(self) -> None:
        spec = DEFAULT_CAPABILITY_REGISTRY.get("get_overview_population_pyramid")
        handler = _handlers(pyramid_sheet=_pyramid_sheet())["get_overview_population_pyramid"]

        for record in handler({"region": "水戸市"}):
            self.assertEqual(tuple(record), spec.output_fields)

    def test_handler_requires_the_pyramid_sheet(self) -> None:
        handler = _handlers()["get_overview_population_pyramid"]

        with self.assertRaisesRegex(ValueError, "「人口ピラミッド」シート"):
            handler({"region": "水戸市"})

    def test_handler_does_not_mutate_the_pyramid_sheet(self) -> None:
        sheet = _pyramid_sheet()
        original = sheet.copy(deep=True)

        _handlers(pyramid_sheet=sheet)["get_overview_population_pyramid"]({"region": "水戸市", "grouping": "各歳"})

        pd.testing.assert_frame_equal(sheet, original)


class OverviewCauseFeatureCapabilityTest(unittest.TestCase):
    def test_records_match_the_screen_values_and_order(self) -> None:
        target, cause = fixed_overview_dataframe(), _cause_dataframe()
        screen = build_cause_features(target, cause, "水戸市")["features"]

        records = build_cause_feature_records(target, cause, "水戸市")

        self.assertEqual([r["feature"] for r in records], [item["name"] for item in screen])
        self.assertEqual([r["z_score"] for r in records], [item["z_score"] for item in screen])
        self.assertEqual([r["value"] for r in records], [item["raw_value"] for item in screen])
        self.assertEqual([r["all_region_mean"] for r in records], [item["mean"] for item in screen])
        self.assertNotIn("定数列", [r["feature"] for r in records])

    def test_variable_type_direction_and_rank_within_type(self) -> None:
        records = build_cause_feature_records(fixed_overview_dataframe(), _cause_dataframe(), "水戸市")

        explanatory = [r for r in records if r["variable_type"] == "説明変数（想定される原因）"]
        self.assertEqual([r["feature"] for r in explanatory], ["一般診療所数（10万人当たり）", "財政力指数"])
        self.assertEqual([r["abs_z_rank"] for r in explanatory], [1, 2])
        self.assertEqual(explanatory[0]["direction"], "平均より高い")
        targets = [r for r in records if r["variable_type"] == "目的変数（人口関係データの率）"]
        self.assertEqual(targets[0]["abs_z_rank"], 1)
        self.assertLess(records.index(targets[-1]), records.index(explanatory[0]))

    def test_handler_output_matches_registered_output_fields(self) -> None:
        spec = DEFAULT_CAPABILITY_REGISTRY.get("get_overview_cause_features")
        handler = _handlers(cause_dataframe=_cause_dataframe())["get_overview_cause_features"]

        for record in handler({"region": "水戸市"}):
            self.assertEqual(tuple(record), spec.output_fields)

    def test_handler_requires_both_sheets(self) -> None:
        without_cause = _handlers()["get_overview_cause_features"]
        without_population_sheet = _handlers(
            sheet_names=("想定される原因",), cause_dataframe=_cause_dataframe(),
        )["get_overview_cause_features"]

        for handler in (without_cause, without_population_sheet):
            with self.assertRaisesRegex(ValueError, "「人口関係データ」と「想定される原因」のシートが必要"):
                handler({"region": "水戸市"})


class OverviewFeatureRankingCapabilityTest(unittest.TestCase):
    def test_explanatory_ranking_matches_the_screen_values(self) -> None:
        target, cause = fixed_overview_dataframe(), _cause_dataframe()
        screen = build_feature_ranking_from_sheets("財政力指数", "水戸市", target_sheet=target, explanatory_sheet=cause)

        records = build_feature_ranking_records(target, cause, "財政力指数", "水戸市")

        self.assertEqual([(r["rank"], r["region"], r["value"]) for r in records],
                         [(item["rank"], item["region"], item["value"]) for item in screen["items"]])
        self.assertEqual([(r["rank"], r["region"]) for r in records],
                         [(1, "つくば市"), (2, "水戸市"), (3, "日立市"), (3, "土浦市")])
        self.assertEqual({r["all_region_mean"] for r in records}, {screen["mean"]})
        self.assertEqual([r["region"] for r in records if r["is_selected_region"]], ["水戸市"])
        self.assertEqual({r["region_count"] for r in records}, {4})

    def test_target_rate_is_ranked_from_the_population_data(self) -> None:
        records = build_feature_ranking_records(fixed_overview_dataframe(), _cause_dataframe(), "出生率", "水戸市")

        self.assertEqual(records[0]["region"], "つくば市")
        self.assertAlmostEqual(records[0]["value"], 2300 / 250000)

    def test_unknown_feature_suggests_close_names(self) -> None:
        with self.assertRaisesRegex(ValueError, "近い指標名：一般診療所数（10万人当たり）"):
            build_feature_ranking_records(fixed_overview_dataframe(), _cause_dataframe(), "一般診療所数", "水戸市")

    def test_handler_output_matches_registered_output_fields(self) -> None:
        spec = DEFAULT_CAPABILITY_REGISTRY.get("get_overview_feature_ranking")
        handler = _handlers(cause_dataframe=_cause_dataframe())["get_overview_feature_ranking"]

        for record in handler({"region": "水戸市", "feature": "財政力指数"}):
            self.assertEqual(tuple(record), spec.output_fields)

    def test_handler_requires_both_sheets(self) -> None:
        handler = _handlers()["get_overview_feature_ranking"]

        with self.assertRaisesRegex(ValueError, "「想定される原因」のシートが必要"):
            handler({"region": "水戸市", "feature": "財政力指数"})



class OverviewUnknownMetricTest(unittest.TestCase):
    def _agent_handlers(self):
        return build_overview_capability_handlers(
            fixed_overview_dataframe(), sheet_names=FIXED_OVERVIEW_SHEET_NAMES,
            is_pca_ready=False, is_impact_ready=False,
            cause_dataframe=_cause_dataframe(), reject_unknown_metrics=True,
        )

    def test_cause_metric_points_to_the_cause_tools(self) -> None:
        handlers = self._agent_handlers()
        calls = (
            (handlers["get_overview_region_metric"], {"region": "水戸市", "metric": "財政力指数"}),
            (handlers["get_overview_compare_diff"],
             {"region": "水戸市", "compare_region": "日立市", "metric": "財政力指数"}),
        )
        for handler, arguments in calls:
            with self.assertRaises(ValueError) as raised:
                handler(arguments)
            self.assertIn("get_overview_cause_features", str(raised.exception))
            self.assertIn("get_overview_feature_ranking", str(raised.exception))

    def test_unknown_metric_suggests_close_names(self) -> None:
        with self.assertRaisesRegex(ValueError, "近い指標名：.*出生率"):
            self._agent_handlers()["get_overview_region_metric"]({"region": "水戸市", "metric": "出生"})

    def test_found_metrics_return_the_same_records_as_before(self) -> None:
        arguments = {"region": "水戸市", "metric": ["出生率", "財政力指数"]}

        agent = self._agent_handlers()["get_overview_region_metric"](arguments)
        legacy = _handlers()["get_overview_region_metric"](arguments)

        self.assertEqual(agent, legacy)
        self.assertEqual([r["metric"] for r in agent], ["出生率"])

    def test_legacy_handlers_still_return_an_empty_list(self) -> None:
        records = _handlers(cause_dataframe=_cause_dataframe())["get_overview_region_metric"](
            {"region": "水戸市", "metric": "財政力指数"})

        self.assertEqual(records, [])


if __name__ == "__main__":
    unittest.main()
