from __future__ import annotations

import copy
import unittest

import pandas as pd

from app.services.chatbot.context import (
    AnalysisSnapshot,
    assemble_analysis_context,
    context_version_for_snapshot,
)


def _snapshot() -> AnalysisSnapshot:
    return AnalysisSnapshot(
        dataframe=pd.DataFrame({"市町村": ["水戸市", "日立市"], "人口": [100, 100], "転入数": [2, 1]}),
        cause_dataframe=None,
        pca_result={
            "regions": ["水戸市", "日立市"],
            "scores": [[1.0], [-1.0]],
            "explained_variance_ratio": [0.7],
            "source_sheet": "想定される原因",
        },
        pca_components_count=1,
        pca_labels={"PC1": "都市性"},
        impact_result=None,
    )


class ContextAssemblerTest(unittest.TestCase):
    def test_builds_overview_pack_without_mutating_snapshot(self) -> None:
        snapshot = _snapshot()
        original_df = snapshot.dataframe.copy(deep=True)

        pack = assemble_analysis_context("overview", "水戸市", snapshot=snapshot)

        self.assertEqual(pack.screen, "overview")
        self.assertEqual(dict(pack.analysis_state), {"data": "ready"})
        self.assertTrue(pack.facts)
        pd.testing.assert_frame_equal(snapshot.dataframe, original_df)

    def test_same_state_has_stable_version(self) -> None:
        snapshot = _snapshot()
        first = assemble_analysis_context("pca", "水戸市", snapshot=snapshot)
        second = assemble_analysis_context("pca", "水戸市", snapshot=copy.deepcopy(snapshot))
        self.assertEqual(first.context_version, second.context_version)
        self.assertEqual(context_version_for_snapshot(snapshot), first.context_version)

    def test_snapshot_version_rejects_unrelated_values(self) -> None:
        with self.assertRaisesRegex(TypeError, "AnalysisSnapshot"):
            context_version_for_snapshot(object())  # type: ignore[arg-type]

    def test_missing_analysis_is_explicit_and_has_no_facts(self) -> None:
        snapshot = _snapshot()
        snapshot.impact_result = None
        pack = assemble_analysis_context("impact", "水戸市", target="人口増減率", snapshot=snapshot)
        self.assertEqual(dict(pack.analysis_state)["impact"], "missing")
        self.assertEqual(pack.facts, ())

    def test_simulation_result_must_match_region(self) -> None:
        with self.assertRaisesRegex(ValueError, "does not match"):
            assemble_analysis_context(
                "simulation",
                "水戸市",
                simulation_result={"region": "日立市"},
                snapshot=_snapshot(),
            )

    def test_stale_simulation_is_not_used_after_analysis_is_cleared(self) -> None:
        snapshot = _snapshot()
        snapshot.pca_result = None
        snapshot.impact_result = None
        result = {
            "region": "水戸市", "target": "人口増減率", "unit": "%ポイント",
            "baseline": {"predicted": 0.0, "actual": 0.0}, "after": 0.1, "delta": 0.1,
            "context_version": "old-version",
        }

        pack = assemble_analysis_context("simulation", "水戸市", simulation_result=result, snapshot=snapshot)

        self.assertEqual(pack.facts, ())
        self.assertEqual(dict(pack.analysis_state), {"pca": "missing", "impact": "missing", "simulation": "missing"})

    def test_simulation_version_must_match_current_analysis(self) -> None:
        snapshot = _snapshot()
        snapshot.impact_result = {"targets": {}, "derived_contributions": {}}
        result = {"region": "水戸市", "context_version": "old-version"}

        with self.assertRaisesRegex(ValueError, "context_version"):
            assemble_analysis_context("simulation", "水戸市", simulation_result=result, snapshot=snapshot)

    def test_current_simulation_version_is_accepted(self) -> None:
        snapshot = _snapshot()
        snapshot.impact_result = {"targets": {}, "derived_contributions": {}}
        current_version = assemble_analysis_context("pca", "水戸市", snapshot=snapshot).context_version
        result = {
            "region": "水戸市", "target": "人口増減率", "unit": "%ポイント",
            "baseline": {"predicted": 0.0, "actual": 0.0}, "after": 0.1, "delta": 0.1,
            "context_version": current_version,
        }

        pack = assemble_analysis_context("simulation", "水戸市", simulation_result=result, snapshot=snapshot)

        self.assertTrue(pack.facts)
        self.assertEqual(dict(pack.analysis_state)["simulation"], "ready")

    def test_rejects_unsupported_screen(self) -> None:
        with self.assertRaisesRegex(ValueError, "unsupported"):
            assemble_analysis_context("summary", "水戸市", snapshot=_snapshot())


if __name__ == "__main__":
    unittest.main()
