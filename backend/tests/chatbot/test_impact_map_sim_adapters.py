from __future__ import annotations

import copy
import math
import unittest

from app.services.chatbot.adapters.impact import build_impact_evidence
from app.services.chatbot.adapters.simulation import build_simulation_evidence
from app.services.chatbot.adapters.twodmap import build_twodmap_evidence


class AnalysisAdaptersTest(unittest.TestCase):
    def test_impact_extracts_contributions_without_mutation(self) -> None:
        source = {"targets": {"転入率": {"adj_r_squared": 0.7, "contributions": {"labels": ["雇用", "住宅"], "values": [0.4, -0.2]}}}, "derived_contributions": {}}
        original = copy.deepcopy(source)
        evidence = build_impact_evidence(source, "転入率", "v1")
        self.assertEqual(source, original)
        self.assertEqual([item.value for item in evidence], [0.4, -0.2, 0.7])
        self.assertTrue(all("因果" in item.interpretation_limit for item in evidence))
        self.assertEqual(evidence[0].unit, "%ポイント / 標準化値1単位")
        self.assertEqual(evidence[0].provenance, "impact_result.targets.転入率.contributions.values[0]")

    def test_impact_supports_derived_target_and_region(self) -> None:
        source = {"targets": {}, "derived_contributions": {"人口増減率": {"labels": ["雇用"], "values": [0.3]}}}
        evidence = build_impact_evidence(source, "人口増減率", "v2", "水戸市")
        self.assertEqual(len(evidence), 1)
        self.assertEqual(evidence[0].region, "水戸市")
        self.assertEqual(
            evidence[0].provenance,
            "impact_result.derived_contributions.人口増減率.values[0]",
        )

    def test_impact_skips_non_finite_values_and_keeps_valid_facts(self) -> None:
        source = {
            "targets": {
                "転入率": {
                    "adj_r_squared": math.nan,
                    "contributions": {
                        "labels": ["有効", "NaN", "Infinity"],
                        "values": [0.4, math.nan, math.inf],
                    },
                }
            },
            "derived_contributions": {},
        }
        evidence = build_impact_evidence(source, "転入率", "v1")
        self.assertEqual([(item.metric, item.value) for item in evidence], [("有効の寄与度", 0.4)])

    def test_twodmap_records_axis_semantics(self) -> None:
        source = {"region": "水戸市", "target": "人口増減率", "points": [{"name": "雇用", "x": 55.0, "y": 0.3, "quadrant": "①右上", "cluster": 1}]}
        original = copy.deepcopy(source)
        evidence = build_twodmap_evidence(source, "v1")
        self.assertEqual(source, original)
        self.assertEqual([(e.metric, e.unit) for e in evidence], [("雇用の標準化値", "標準化値（平均0・標準偏差1）"), ("雇用の寄与度", "%ポイント / 標準化値1単位"), ("雇用の象限", "象限")])
        self.assertTrue(all("x軸は標準化値、y軸は寄与度" in e.interpretation_limit for e in evidence))

    def test_twodmap_skips_non_finite_points(self) -> None:
        source = {
            "region": "水戸市",
            "target": "人口増減率",
            "points": [
                {"name": "有効", "x": 55.0, "y": 0.3, "quadrant": "①右上"},
                {"name": "無効", "x": math.nan, "y": math.inf, "quadrant": "①右上"},
            ],
        }
        evidence = build_twodmap_evidence(source, "v1")
        self.assertEqual({item.metric.split("の")[0] for item in evidence}, {"有効"})

    def test_simulation_extracts_main_values_and_effects(self) -> None:
        source = {"region": "水戸市", "target": "人口増減率", "baseline": {"predicted": -0.5, "actual": -0.6}, "after": -0.2, "delta": 0.3, "unit": "%ポイント", "variable_effects": [{"name": "雇用", "target_delta": 0.2}], "pc_effects": [{"pc": "PC1", "target_delta": 0.1}], "warnings": []}
        original = copy.deepcopy(source)
        evidence = build_simulation_evidence(source, "v1")
        self.assertEqual(source, original)
        self.assertEqual(len(evidence), 6)
        self.assertTrue(all(e.unit == "%ポイント" for e in evidence))
        self.assertTrue(all("what-if" in e.interpretation_limit and "保証しない" in e.interpretation_limit for e in evidence))

    def test_simulation_skips_non_finite_values(self) -> None:
        source = {
            "region": "水戸市", "target": "人口増減率", "unit": "%ポイント",
            "baseline": {"predicted": -0.5, "actual": math.nan},
            "after": math.inf, "delta": 0.3,
            "variable_effects": [{"name": "有効", "target_delta": 0.2}, {"name": "無効", "target_delta": math.nan}],
        }
        evidence = build_simulation_evidence(source, "v1")
        self.assertEqual({item.metric for item in evidence}, {"分析時点の推計値", "試算変化量", "有効による試算変化量"})

    def test_missing_or_none_values_raise_value_error(self) -> None:
        calls = (
            lambda: build_impact_evidence(None, "転入率", "v1"),
            lambda: build_twodmap_evidence({"region": "水戸市", "target": "人口増減率", "points": [{"name": "雇用", "x": None, "y": 0.2, "quadrant": "①右上"}]}, "v1"),
            lambda: build_simulation_evidence({"region": "水戸市", "target": "人口増減率", "baseline": {"predicted": 1, "actual": 1}, "after": 2, "delta": None, "unit": "%ポイント"}, "v1"),
        )
        for call in calls:
            with self.subTest(call=call), self.assertRaises(ValueError):
                call()


if __name__ == "__main__":
    unittest.main()
