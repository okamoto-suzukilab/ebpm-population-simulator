from __future__ import annotations

import unittest
from dataclasses import FrozenInstanceError

from app.services.chatbot.checker import check_answer, evidence_citation_id
from app.services.chatbot.evidence import AnalysisEvidence, AnalysisEvidencePack


def _pack(value: float = 0.1234, unit: str = "coefficient") -> AnalysisEvidencePack:
    fact = AnalysisEvidence(
        region="水戸市",
        target="人口増減率",
        metric="偏回帰係数",
        value=value,
        unit=unit,
        provenance="impact.contributions.values[0]",
        interpretation_limit="因果効果ではない",
        context_version="v1",
    )
    return AnalysisEvidencePack("v1", "水戸市", "impact", (("impact", "ready"),), (fact,))


class CheckerTest(unittest.TestCase):
    def test_accepts_exact_and_rounded_evidence_numbers(self) -> None:
        pack = _pack()
        citation = evidence_citation_id(pack.facts[0].provenance)

        result = check_answer("係数は+0.12です。", [citation], pack)

        self.assertTrue(result.passed)
        self.assertEqual(result.to_dict(), {"pass": True, "errors": []})

    def test_percent_conversion_requires_explicit_ratio_unit(self) -> None:
        self.assertFalse(check_answer("値は12.34%です。", [], _pack()).passed)
        self.assertTrue(
            check_answer("値は12.34%です。", [], _pack(unit="比率（1.0 = 100%）")).passed
        )

    def test_structural_component_number_is_not_treated_as_analysis_value(self) -> None:
        self.assertTrue(check_answer("第1主成分は高めです。", [], _pack(52.3)).passed)

    def test_accepts_comma_separated_negative_number(self) -> None:
        result = check_answer("値は−1,234.5です。", [], _pack(-1234.5))

        self.assertTrue(result.passed)

    def test_rejects_unknown_citation(self) -> None:
        result = check_answer("結果を説明します。", ["analysis:missing"], _pack())

        self.assertFalse(result.passed)
        self.assertEqual(result.errors[0].code, "unknown_citation")

    def test_rejects_number_absent_from_evidence(self) -> None:
        result = check_answer("係数は0.98です。", [], _pack())

        self.assertEqual([error.code for error in result.errors], ["ungrounded_number"])

    def test_rejects_affirmative_causal_claims(self) -> None:
        claims = (
            "この指標が原因です。",
            "この施策を実施すれば必ず改善します。",
            "両者には因果関係があると考えられます。",
        )
        for claim in claims:
            with self.subTest(claim=claim):
                result = check_answer(claim, [], _pack())
                self.assertIn("prohibited_causal_claim", [error.code for error in result.errors])

    def test_allows_explicit_causal_caution(self) -> None:
        result = check_answer("PC1と4象限は、この指標が原因ではない点に注意してください。", [], _pack())

        self.assertTrue(result.passed)

    def test_allows_safe_missing_evidence_messages(self) -> None:
        empty = AnalysisEvidencePack("v1", "水戸市", "impact", (("impact", "missing"),), ())
        for answer in ("資料に記載がありません。", "分析未実行のため数値は説明できません。"):
            with self.subTest(answer=answer):
                self.assertTrue(check_answer(answer, [], empty).passed)

    def test_result_is_immutable(self) -> None:
        result = check_answer("説明です。", [], _pack())

        with self.assertRaises(FrozenInstanceError):
            result.passed = False  # type: ignore[misc]


if __name__ == "__main__":
    unittest.main()
