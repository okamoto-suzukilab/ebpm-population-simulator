from __future__ import annotations

import copy
import unittest
from unittest.mock import patch

from app.api.routes import simulation
from app.services.data_processor import (
    clear_pca_state,
    get_stored_simulation_result,
    store_simulation_result,
)


class SimulationStateTest(unittest.TestCase):
    def tearDown(self) -> None:
        clear_pca_state()

    def test_store_is_defensively_copied(self) -> None:
        result = {"region": "水戸市", "context_version": "v1", "delta": 0.1}
        original = copy.deepcopy(result)
        store_simulation_result(result)
        result["delta"] = 99
        loaded = get_stored_simulation_result()
        loaded["delta"] = 88  # type: ignore[index]

        self.assertEqual(get_stored_simulation_result(), original)

    def test_clear_pca_state_also_clears_simulation(self) -> None:
        store_simulation_result({"region": "水戸市", "context_version": "v1"})
        clear_pca_state()
        self.assertIsNone(get_stored_simulation_result())

    def test_simulation_endpoint_stores_versioned_result(self) -> None:
        request = simulation.SimulationRequest(
            region="水戸市", target="人口増減率", variable_changes=[], pc_changes=[]
        )
        calculated = {
            "region": "水戸市", "target": "人口増減率", "unit": "%ポイント",
            "baseline": {"predicted": 0.0, "actual": 0.0}, "after": 0.1, "delta": 0.1,
        }
        with (
            patch.object(simulation, "get_stored_pca_result", return_value={"pca": True}),
            patch.object(simulation, "get_stored_impact_result", return_value={"impact": True}),
            patch.object(simulation, "get_stored_sheets", return_value=object()),
            patch.object(simulation, "run_simulation", return_value=calculated),
            patch.object(simulation, "current_context_version", return_value="context-v1"),
        ):
            response = simulation.run_simulation_endpoint(request)

        self.assertEqual(response["context_version"], "context-v1")
        self.assertEqual(get_stored_simulation_result(), response)


if __name__ == "__main__":
    unittest.main()
