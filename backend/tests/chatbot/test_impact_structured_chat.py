from __future__ import annotations

import json
import unittest
from unittest.mock import Mock

from app.services.chatbot.context import AnalysisSnapshot, context_version_for_snapshot
from app.services.chatbot.impact_structured_chat import generate_impact_structured_answer


UNIT = "%ポイント / 標準化値1単位"


def _snapshot() -> AnalysisSnapshot:
    return AnalysisSnapshot(
        dataframe=None,
        cause_dataframe=None,
        pca_result=None,
        pca_components_count=2,
        pca_labels={},
        impact_result={
            "n_components": 2,
            "targets": {
                "転入率": {
                    "adj_r_squared": 0.64,
                    "contributions": {
                        "labels": ["住宅", "所得", "医療"],
                        "values": [-0.8, 0.5, 0.2],
                    },
                },
                "転出率": {
                    "adj_r_squared": 0.36,
                    "contributions": {
                        "labels": ["住宅", "所得"],
                        "values": [0.4, -0.1],
                    },
                },
            },
            "derived_contributions": {
                "人口増減率": {
                    "labels": ["住宅", "所得"],
                    "values": [-1.2, 0.6],
                }
            },
        },
    )


def _answer_for_first_fact(*, text: str):
    def completion(**kwargs):
        request = json.loads(kwargs["user_prompt"])
        fact = request["facts"]["facts"][0]
        return json.dumps(
            {
                "context_version": request["facts"]["context_version"],
                "claims": [{"text": text, "fact_ids": [fact["fact_id"]]}],
                "suggested_questions": ["転入率のモデル概要を教えて"],
            },
            ensure_ascii=False,
        )

    return completion


class ImpactStructuredChatTest(unittest.TestCase):
    def test_general_knowledge_is_answered_without_analysis_or_llm(self) -> None:
        completion = Mock(side_effect=AssertionError("LLM must not run"))
        snapshotter = Mock(side_effect=AssertionError("snapshot must not be read"))

        result = generate_impact_structured_answer(
            api_key="secret",
            message="じゅうかいき分析って何？",
            completion=completion,
            snapshotter=snapshotter,
        )

        self.assertEqual(result["answer_mode"], "impact_general_guidance")
        self.assertIn("1つの目的変数", result["answer"])
        self.assertIn("複数の説明変数", result["answer"])
        self.assertIn("因果効果", result["answer"])
        completion.assert_not_called()
        snapshotter.assert_not_called()

    def test_target_scope_only_returns_target_specific_choices(self) -> None:
        snapshot = _snapshot()
        completion = Mock(side_effect=AssertionError("LLM must not run"))

        result = generate_impact_structured_answer(
            api_key="secret",
            message="人口増減率に関する質問をしたい",
            completion=completion,
            snapshotter=lambda: snapshot,
        )

        self.assertEqual(result["answer_mode"], "impact_clarification")
        self.assertEqual(result["answer"], "人口増減率について、どの内容を確認しますか？")
        self.assertTrue(result["suggested_questions"])
        self.assertTrue(
            all("人口増減率" in question for question in result["suggested_questions"])
        )
        completion.assert_not_called()

    def test_voice_typo_question_returns_the_strongest_coefficient(self) -> None:
        snapshot = _snapshot()
        completion = Mock(
            wraps=_answer_for_first_fact(
                text=(
                    "目的変数は人口増減率、説明変数は住宅で、標準化した入力の係数は"
                    f"-1.2{UNIT}です。"
                )
            )
        )

        result = generate_impact_structured_answer(
            api_key="secret",
            message="人口増減率の変化域計数で一番効いているのは？",
            completion=completion,
            snapshotter=lambda: snapshot,
            current_version=lambda: context_version_for_snapshot(snapshot),
        )

        self.assertEqual(result["answer_mode"], "impact_structured")
        self.assertIn("住宅", result["answer"])
        self.assertIn("-1.2", result["answer"])
        self.assertIn("係数第1位", result["citations"][0]["label"])
        self.assertEqual(completion.call_count, 1)

    def test_target_is_inferred_and_top_coefficient_is_grounded(self) -> None:
        snapshot = _snapshot()
        result = generate_impact_structured_answer(
            api_key="secret",
            message="転入率で係数の絶対値が大きい説明変数を上位1件教えて",
            completion=_answer_for_first_fact(
                text=f"目的変数は転入率、説明変数は住宅で、標準化した入力の係数は-0.8{UNIT}です。"
            ),
            snapshotter=lambda: snapshot,
            current_version=lambda: context_version_for_snapshot(snapshot),
        )

        self.assertEqual(result["answer_mode"], "impact_structured")
        self.assertIn("-0.8", result["answer"])
        self.assertEqual(result["omitted_claim_count"], 0)
        self.assertTrue(result["citations"][0]["id"].startswith("impact:"))
        self.assertIn("転入率 / 住宅 / 係数第1位", result["citations"][0]["label"])
        self.assertTrue(any("因果効果ではない" in item for item in result["caveats"]))

    def test_numeric_coefficient_without_unit_is_removed(self) -> None:
        snapshot = _snapshot()
        result = generate_impact_structured_answer(
            api_key="secret",
            message="転入率で係数の絶対値が大きい説明変数を上位1件教えて",
            completion=_answer_for_first_fact(
                text="目的変数は転入率、説明変数は住宅で、標準化した入力の係数は-0.8です。"
            ),
            snapshotter=lambda: snapshot,
            current_version=lambda: context_version_for_snapshot(snapshot),
        )

        self.assertNotIn("-0.8", result["answer"])
        self.assertEqual(result["omitted_claim_count"], 1)
        self.assertEqual(result["citations"], [])

    def test_numeric_coefficient_with_wrong_standardization_is_removed(self) -> None:
        snapshot = _snapshot()
        result = generate_impact_structured_answer(
            api_key="secret",
            message="転入率で係数の絶対値が大きい説明変数を上位1件教えて",
            completion=_answer_for_first_fact(
                text=f"目的変数は転入率、説明変数は住宅で、実数1単位あたりの係数は-0.8{UNIT}です。"
            ),
            snapshotter=lambda: snapshot,
            current_version=lambda: context_version_for_snapshot(snapshot),
        )

        self.assertEqual(result["omitted_claim_count"], 1)

    def test_causal_interpretation_is_removed_but_qualification_is_allowed(self) -> None:
        snapshot = _snapshot()
        for text, accepted in (
            ("説明変数は住宅で、住宅を増やせば転入率が増える。", False),
            ("説明変数は住宅ですが、住宅を増やせば転入率が増えるとは限りません。", True),
        ):
            with self.subTest(text=text):
                result = generate_impact_structured_answer(
                    api_key="secret",
                    message="転入率で係数の絶対値が大きい説明変数を上位1件教えて",
                    completion=_answer_for_first_fact(text=text),
                    snapshotter=lambda: snapshot,
                    current_version=lambda: context_version_for_snapshot(snapshot),
                )
                self.assertEqual(result["omitted_claim_count"], 0 if accepted else 1)

    def test_missing_target_returns_clarification_without_answer_llm(self) -> None:
        snapshot = _snapshot()
        completion = Mock(side_effect=AssertionError("answer LLM must not run"))
        result = generate_impact_structured_answer(
            api_key="secret",
            message="係数の絶対値が大きい説明変数を教えて",
            completion=completion,
            snapshotter=lambda: snapshot,
        )

        self.assertEqual(result["answer_mode"], "impact_clarification")
        self.assertIn("目的変数", result["answer"])
        self.assertEqual(len(result["suggested_questions"]), 3)
        completion.assert_not_called()

    def test_selected_target_takes_precedence_over_other_question_text(self) -> None:
        snapshot = _snapshot()
        result = generate_impact_structured_answer(
            api_key="secret",
            message="係数の絶対値が大きい説明変数を上位1件教えて",
            current_target="人口増減率",
            completion=_answer_for_first_fact(
                text=f"目的変数は人口増減率、説明変数は住宅で、標準化した入力の係数は-1.2{UNIT}です。"
            ),
            snapshotter=lambda: snapshot,
            current_version=lambda: context_version_for_snapshot(snapshot),
        )

        self.assertIn("人口増減率", result["answer"])
        self.assertIn("-1.2", result["answer"])

    def test_question_target_mismatch_with_selected_target_is_clarified(self) -> None:
        snapshot = _snapshot()
        completion = Mock(side_effect=AssertionError("answer LLM must not run"))
        result = generate_impact_structured_answer(
            api_key="secret",
            message="転出率で係数の絶対値が大きい説明変数を教えて",
            current_target="転入率",
            completion=completion,
            snapshotter=lambda: snapshot,
        )

        self.assertEqual(result["answer_mode"], "impact_clarification")
        completion.assert_not_called()

    def test_unexecuted_impact_returns_bounded_response(self) -> None:
        snapshot = _snapshot()
        snapshot.impact_result = None
        completion = Mock(side_effect=AssertionError("LLM must not run"))
        result = generate_impact_structured_answer(
            api_key="secret",
            message="転入率のモデル概要は？",
            completion=completion,
            snapshotter=lambda: snapshot,
        )

        self.assertIn("未実行", result["answer"])
        completion.assert_not_called()

    def test_adjusted_r_squared_percentage_is_grounded(self) -> None:
        snapshot = _snapshot()
        result = generate_impact_structured_answer(
            api_key="secret",
            message="転入率の決定係数を教えて",
            completion=_answer_for_first_fact(
                text="目的変数は転入率で、自由度調整済み決定係数は64%です。"
            ),
            snapshotter=lambda: snapshot,
            current_version=lambda: context_version_for_snapshot(snapshot),
        )

        self.assertIn("64%", result["answer"])
        self.assertEqual(result["omitted_claim_count"], 0)


if __name__ == "__main__":
    unittest.main()
