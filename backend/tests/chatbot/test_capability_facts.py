from __future__ import annotations

import unittest
from types import MappingProxyType

from app.services.chatbot.planner.execution import CapabilityExecution, OperationPlanExecution
from app.services.chatbot.planner.facts import (
    FactBuildError,
    build_capability_fact_pack,
)


def _execution(*records: dict[str, object]) -> OperationPlanExecution:
    return OperationPlanExecution(
        capabilities=(
            CapabilityExecution(
                capability_name="get_pca_top_features",
                arguments=MappingProxyType({"component": 1, "limit": 5}),
                records=tuple(MappingProxyType(record) for record in records),
                limitations=("PCAは因果関係を示さない。",),
            ),
        )
    )


class CapabilityFactsTest(unittest.TestCase):
    def test_builds_one_versioned_fact_per_capability_record(self) -> None:
        pack = build_capability_fact_pack(
            _execution(
                {"feature": "人口", "mixing_ratio": 0.6, "rank": 1},
                {"feature": "住宅", "mixing_ratio": 0.4, "rank": 2},
            ),
            context_version="ctx-1",
        )

        self.assertEqual(pack.context_version, "ctx-1")
        self.assertEqual(len(pack.facts), 2)
        self.assertEqual(pack.facts[0].record_index, 0)
        self.assertEqual(pack.facts[0].values["feature"], "人口")
        self.assertEqual(pack.facts[0].arguments["component"], 1)
        self.assertEqual(pack.facts[0].limitations, ("PCAは因果関係を示さない。",))
        self.assertTrue(pack.facts[0].fact_id.startswith("pca:"))
        self.assertNotEqual(pack.facts[0].fact_id, pack.facts[1].fact_id)

    def test_fact_ids_are_deterministic_and_change_with_context(self) -> None:
        execution = _execution({"feature": "人口", "mixing_ratio": 0.6, "rank": 1})

        first = build_capability_fact_pack(execution, context_version="ctx-1")
        repeated = build_capability_fact_pack(execution, context_version="ctx-1")
        changed = build_capability_fact_pack(execution, context_version="ctx-2")

        self.assertEqual(first.facts[0].fact_id, repeated.facts[0].fact_id)
        self.assertNotEqual(first.facts[0].fact_id, changed.facts[0].fact_id)

    def test_general_pca_knowledge_uses_method_namespace(self) -> None:
        execution = OperationPlanExecution(
            capabilities=(
                CapabilityExecution(
                    capability_name="get_pca_interpretation_guidance",
                    arguments=MappingProxyType({"aspects": ("labeling_guidance",)}),
                    records=(MappingProxyType({"topic": "主成分ラベルの付け方"}),),
                    limitations=("一般的なPCAの解釈である。",),
                ),
            )
        )

        pack = build_capability_fact_pack(execution, context_version="ctx-1")

        self.assertTrue(pack.facts[0].fact_id.startswith("pca-method:"))

    def test_impact_capability_uses_impact_namespace(self) -> None:
        execution = OperationPlanExecution(
            capabilities=(
                CapabilityExecution(
                    capability_name="get_impact_target_summary",
                    arguments=MappingProxyType({"target": "転入率"}),
                    records=(MappingProxyType({"target": "転入率"}),),
                    limitations=("因果効果ではない。",),
                ),
            )
        )

        pack = build_capability_fact_pack(execution, context_version="ctx-impact")

        self.assertTrue(pack.facts[0].fact_id.startswith("impact:"))

    def test_to_dict_returns_json_native_copies(self) -> None:
        pack = build_capability_fact_pack(
            _execution({"feature": "人口", "tags": ("正", "上位"), "rank": 1}),
            context_version="ctx-1",
        )

        result = pack.to_dict()
        result["facts"][0]["values"]["tags"].append("変更")

        self.assertEqual(pack.facts[0].values["tags"], ("正", "上位"))

    def test_rejects_non_finite_values(self) -> None:
        with self.assertRaises(FactBuildError) as raised:
            build_capability_fact_pack(
                _execution({"feature": "人口", "mixing_ratio": float("nan"), "rank": 1}),
                context_version="ctx-1",
            )

        self.assertEqual(raised.exception.code, "non_finite_value")

    def test_rejects_values_larger_than_safe_sequence_limit(self) -> None:
        with self.assertRaises(FactBuildError) as raised:
            build_capability_fact_pack(
                _execution({"values": tuple(range(21))}),
                context_version="ctx-1",
            )

        self.assertEqual(raised.exception.code, "value_too_large")

    def test_rejects_more_facts_than_requested_limit(self) -> None:
        records = tuple({"rank": index} for index in range(3))

        with self.assertRaises(FactBuildError) as raised:
            build_capability_fact_pack(
                _execution(*records),
                context_version="ctx-1",
                max_facts=2,
            )

        self.assertEqual(raised.exception.code, "too_many_facts")


class OverviewCapabilityFactsTest(unittest.TestCase):
    def test_overview_capability_uses_overview_namespace(self) -> None:
        execution = OperationPlanExecution(
            capabilities=(
                CapabilityExecution(
                    capability_name="get_overview_region_metric",
                    arguments=MappingProxyType({"region": "水戸市", "metric": "人口増減率"}),
                    records=(MappingProxyType({"metric": "人口増減率", "selected_value_ratio": -0.0044}),),
                    limitations=("記述統計であり因果関係を示さない。",),
                ),
            )
        )

        pack = build_capability_fact_pack(execution, context_version="ctx-1")

        self.assertTrue(pack.facts[0].fact_id.startswith("overview:"))


if __name__ == "__main__":
    unittest.main()
