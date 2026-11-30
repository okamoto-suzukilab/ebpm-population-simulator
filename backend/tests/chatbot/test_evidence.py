from __future__ import annotations

import copy
import json
import math
import unittest
from dataclasses import FrozenInstanceError

from app.services.chatbot.evidence import AnalysisEvidence, AnalysisEvidencePack


def _valid_payload() -> dict[str, object]:
    return {
        "region": "水戸市",
        "target": "人口増減率",
        "metric": "説明変数Aの偏回帰係数",
        "value": 0.1234,
        "unit": "coefficient",
        "provenance": "impact_result",
        "interpretation_limit": "偏回帰係数であり因果効果ではない",
        "context_version": "dataset-1",
    }


class AnalysisEvidenceTest(unittest.TestCase):
    def test_contains_required_context_and_is_json_serialisable(self) -> None:
        evidence = AnalysisEvidence(**_valid_payload())  # type: ignore[arg-type]

        encoded = json.dumps(evidence.to_dict(), ensure_ascii=False, allow_nan=False)

        self.assertEqual(json.loads(encoded), _valid_payload())

    def test_does_not_modify_input_data(self) -> None:
        payload = _valid_payload()
        original = copy.deepcopy(payload)

        evidence = AnalysisEvidence(**payload)  # type: ignore[arg-type]
        exported = evidence.to_dict()
        exported["region"] = "別の地域"

        self.assertEqual(payload, original)
        self.assertEqual(evidence.region, "水戸市")

    def test_is_immutable(self) -> None:
        evidence = AnalysisEvidence(**_valid_payload())  # type: ignore[arg-type]

        with self.assertRaises(FrozenInstanceError):
            evidence.value = 1.0  # type: ignore[misc]

    def test_rejects_nan_and_infinities(self) -> None:
        for invalid_value in (math.nan, math.inf, -math.inf):
            with self.subTest(value=invalid_value):
                payload = _valid_payload()
                payload["value"] = invalid_value
                with self.assertRaisesRegex(ValueError, "must be finite"):
                    AnalysisEvidence(**payload)  # type: ignore[arg-type]

    def test_rejects_non_scalar_values(self) -> None:
        payload = _valid_payload()
        payload["value"] = {"before": 1, "after": 2}

        with self.assertRaisesRegex(TypeError, "JSON scalar"):
            AnalysisEvidence(**payload)  # type: ignore[arg-type]

    def test_rejects_empty_context_fields(self) -> None:
        for field_name in (
            "region",
            "target",
            "metric",
            "unit",
            "provenance",
            "interpretation_limit",
            "context_version",
        ):
            with self.subTest(field=field_name):
                payload = _valid_payload()
                payload[field_name] = "  "
                with self.assertRaisesRegex(ValueError, field_name):
                    AnalysisEvidence(**payload)  # type: ignore[arg-type]


class AnalysisEvidencePackTest(unittest.TestCase):
    def test_exports_bounded_context(self) -> None:
        fact = AnalysisEvidence(**_valid_payload())  # type: ignore[arg-type]
        pack = AnalysisEvidencePack(
            context_version="dataset-1",
            region="水戸市",
            screen="impact",
            analysis_state=(("pca", "ready"), ("impact", "ready")),
            facts=(fact,),
        )

        exported = pack.to_dict()

        self.assertEqual(exported["analysis_state"], {"pca": "ready", "impact": "ready"})
        self.assertEqual(exported["facts"][0]["metric"], "説明変数Aの偏回帰係数")
        json.dumps(exported, ensure_ascii=False, allow_nan=False)

    def test_rejects_fact_from_another_context(self) -> None:
        fact = AnalysisEvidence(**_valid_payload())  # type: ignore[arg-type]
        with self.assertRaisesRegex(ValueError, "context_version"):
            AnalysisEvidencePack("dataset-2", "水戸市", "impact", (), (fact,))

    def test_rejects_fact_from_another_region(self) -> None:
        payload = _valid_payload()
        payload["region"] = "別の地域"
        fact = AnalysisEvidence(**payload)  # type: ignore[arg-type]
        with self.assertRaisesRegex(ValueError, "region"):
            AnalysisEvidencePack("dataset-1", "水戸市", "impact", (), (fact,))

    def test_rejects_unknown_or_duplicate_states(self) -> None:
        with self.assertRaisesRegex(ValueError, "unsupported"):
            AnalysisEvidencePack("v1", "水戸市", "pca", (("pca", "running"),), ())
        with self.assertRaisesRegex(ValueError, "unique"):
            AnalysisEvidencePack("v1", "水戸市", "pca", (("pca", "ready"), ("pca", "missing")), ())


if __name__ == "__main__":
    unittest.main()
