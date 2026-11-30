from __future__ import annotations

import unittest
from types import SimpleNamespace

import pandas as pd

from app.services.analysis.simulation import run_simulation


class SimulationAnalysisContractTest(unittest.TestCase):
    def test_zero_scale_variable_is_rejected_before_standardization(self) -> None:
        pca_result = {
            "columns": ["住宅"],
            "standardized_scales": [0.0],
            "standardized_means": [20.0],
            "region_column": "市町村",
            "scores": [[0.0], [1.0]],
        }
        impact_result = {
            "derived_contributions": {
                "人口増減率": {"labels": ["住宅"], "values": [0.3]},
            },
        }
        request = SimpleNamespace(
            region="水戸市",
            target="人口増減率",
            variable_changes=[SimpleNamespace(name="住宅", mode="percent", value=10.0)],
            pc_changes=[],
        )

        with self.assertRaisesRegex(ValueError, "missing or zero"):
            run_simulation(
                pca_result,
                impact_result,
                pd.DataFrame({"市町村": ["水戸市"], "住宅": [20.0]}),
                request,
            )

    def test_zero_variance_component_is_rejected_before_prediction(self) -> None:
        pca_result = {
            "columns": ["住宅"],
            "standardized_scales": [1.0],
            "standardized_means": [20.0],
            "region_column": "市町村",
            "scores": [[2.0], [2.0]],
        }
        impact_result = {
            "targets": {
                "転入率": {
                    "coefficients": {"PC1": 0.5},
                    "contributions": {"labels": ["住宅"], "values": [0.3]},
                },
            },
        }
        request = SimpleNamespace(
            region="水戸市",
            target="転入率",
            variable_changes=[],
            pc_changes=[SimpleNamespace(pc="PC1", mode="deviation", value=5.0)],
        )

        with self.assertRaisesRegex(ValueError, "(?i)standard deviation.*zero"):
            run_simulation(
                pca_result,
                impact_result,
                pd.DataFrame({"市町村": ["水戸市"], "住宅": [20.0]}),
                request,
            )


if __name__ == "__main__":
    unittest.main()
