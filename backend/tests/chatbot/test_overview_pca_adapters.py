from __future__ import annotations

import copy
import math
import unittest

import pandas as pd

from app.services.chatbot.adapters import build_overview_evidence, build_pca_evidence
from app.services.chatbot.context import AnalysisSnapshot, assemble_analysis_context
from app.services.chatbot.evidence import AnalysisEvidencePack
from app.services.chatbot.evidence import AnalysisEvidence


class OverviewEvidenceAdapterTest(unittest.TestCase):
    def setUp(self) -> None:
        self.df = pd.DataFrame(
            {
                "市町村": ["水戸市", "つくば市", "日立市"],
                "人口": [1000, 2000, 1500],
                "転入数": [20, 20, 15],
                "転出数": [10, 40, 30],
            }
        )

    def test_builds_selected_region_facts_with_limits_and_units(self) -> None:
        evidence = build_overview_evidence(self.df, "水戸市", "upload-1")

        self.assertTrue(evidence)
        self.assertTrue(all(isinstance(item, AnalysisEvidence) for item in evidence))
        self.assertTrue(all(item.region == "水戸市" for item in evidence))
        self.assertTrue(all(item.unit.strip() for item in evidence))
        self.assertTrue(all("因果関係" in item.interpretation_limit for item in evidence))
        self.assertTrue(all(item.provenance == "overview:build_region_overview" for item in evidence))
        self.assertNotIn("つくば市", {item.region for item in evidence})

    def test_does_not_modify_dataframe(self) -> None:
        original = self.df.copy(deep=True)
        build_overview_evidence(self.df, "水戸市", "upload-1")
        pd.testing.assert_frame_equal(self.df, original)

    def test_rejects_unknown_region(self) -> None:
        with self.assertRaisesRegex(ValueError, "見つかりません"):
            build_overview_evidence(self.df, "不存在市", "upload-1")


class PcaEvidenceAdapterTest(unittest.TestCase):
    def setUp(self) -> None:
        self.result = {
            "regions": ["水戸市", "つくば市", "日立市"],
            "scores": [[2.0, -1.0], [0.0, 0.0], [-2.0, 1.0]],
            "explained_variance_ratio": [0.6, 0.3],
            "source_sheet": "想定される原因",
        }

    def test_builds_only_requested_components_and_region(self) -> None:
        evidence = build_pca_evidence(
            self.result,
            "水戸市",
            "pca-1",
            n_components=1,
            labels={"PC1": "都市性"},
        )

        self.assertEqual(len(evidence), 2)
        self.assertEqual({item.region for item in evidence}, {"水戸市"})
        self.assertEqual({item.target for item in evidence}, {"PC1（都市性）"})
        self.assertEqual(
            {item.metric for item in evidence}, {"主成分偏差値", "説明分散比"}
        )
        self.assertTrue(all("因果関係" in item.interpretation_limit for item in evidence))
        self.assertTrue(all("想定される原因" in item.provenance for item in evidence))

    def test_does_not_modify_result_or_labels(self) -> None:
        labels = {"PC1": "都市性"}
        original_result = copy.deepcopy(self.result)
        original_labels = copy.deepcopy(labels)

        build_pca_evidence(self.result, "水戸市", "pca-1", labels=labels)

        self.assertEqual(self.result, original_result)
        self.assertEqual(labels, original_labels)

    def test_rejects_missing_result_and_unknown_region(self) -> None:
        with self.assertRaisesRegex(ValueError, "先にPCA"):
            build_pca_evidence(None, "水戸市", "pca-1")
        with self.assertRaisesRegex(ValueError, "見つかりません"):
            build_pca_evidence(self.result, "不存在市", "pca-1")

    def test_rejects_component_count_out_of_range(self) -> None:
        for invalid in (0, 3):
            with self.subTest(n_components=invalid):
                with self.assertRaises(ValueError):
                    build_pca_evidence(
                        self.result, "水戸市", "pca-1", n_components=invalid
                    )

    def test_skips_non_finite_pca_facts(self) -> None:
        self.result["explained_variance_ratio"] = [0.6, math.nan]
        self.result["scores"] = [[2.0, math.nan], [0.0, math.nan], [-2.0, math.nan]]

        evidence = build_pca_evidence(self.result, "水戸市", "pca-1")

        self.assertTrue(evidence)
        self.assertTrue(all(isinstance(item.value, (int, float)) and math.isfinite(item.value) for item in evidence))


class OverviewCompareRegionEvidenceTest(unittest.TestCase):
    def setUp(self) -> None:
        self.df = pd.DataFrame(
            {
                "市町村": ["水戸市", "つくば市", "日立市"],
                "人口": [1000, 2000, 1500],
                "転入数": [20, 20, 15],
                "転出数": [10, 40, 30],
            }
        )

    def test_compare_region_adds_value_and_difference_under_the_selected_region(self) -> None:
        evidence = build_overview_evidence(self.df, "水戸市", "upload-1", "日立市")

        metrics = {item.metric for item in evidence}
        self.assertIn("比較地域（日立市）の値", metrics)
        self.assertIn("比較地域（日立市）との差", metrics)
        self.assertTrue(all(item.region == "水戸市" for item in evidence))

    def test_without_compare_region_the_evidence_is_unchanged(self) -> None:
        self.assertEqual(
            len(build_overview_evidence(self.df, "水戸市", "upload-1", None)),
            len(build_overview_evidence(self.df, "水戸市", "upload-1")),
        )

    def test_legacy_context_with_compare_region_builds_a_valid_pack(self) -> None:
        snapshot = AnalysisSnapshot(self.df, None, None, None, {}, None)

        pack = assemble_analysis_context("overview", "水戸市", compare_region="日立市", snapshot=snapshot)

        self.assertIsInstance(pack, AnalysisEvidencePack)


if __name__ == "__main__":
    unittest.main()
