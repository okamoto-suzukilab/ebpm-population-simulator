from __future__ import annotations

import json
import unittest
from unittest.mock import Mock

import pandas as pd

from app.services.chatbot.context import AnalysisSnapshot, context_version_for_snapshot
from app.services.chatbot.twodmap_structured_chat import generate_twodmap_structured_answer


X_UNIT = "標準化値（平均0・標準偏差1）"
Y_UNIT = "%ポイント / 標準化値1単位"


def _snapshot() -> AnalysisSnapshot:
    return AnalysisSnapshot(
        dataframe=None,
        cause_dataframe=pd.DataFrame({
            "市町村": ["水戸市", "日立市"],
            "住宅": [20.0, 10.0],
            "所得": [5.0, 15.0],
        }),
        pca_result={
            "columns": ["住宅", "所得"],
            "components": [[0.8, -0.2]],
        },
        pca_components_count=1,
        pca_labels={"PC1": "住環境"},
        impact_result={
            "n_components": 1,
            "targets": {},
            "derived_contributions": {
                "人口増減率": {"labels": ["住宅", "所得"], "values": [0.3, 0.2]},
            },
            "pc_labels": {"PC1": "住環境"},
        },
    )


def _answer(text: str):
    def completion(**kwargs):
        request = json.loads(kwargs["user_prompt"])
        fact = request["facts"]["facts"][0]
        return json.dumps(
            {
                "context_version": request["facts"]["context_version"],
                "claims": [{"text": text, "fact_ids": [fact["fact_id"]]}],
                "suggested_questions": ["左上には何がありますか？"],
            },
            ensure_ascii=False,
        )
    return completion


class TwoDMapStructuredChatTest(unittest.TestCase):
    def test_general_knowledge_does_not_require_analysis_or_llm(self) -> None:
        completion = Mock(side_effect=AssertionError("LLM must not run"))
        snapshotter = Mock(side_effect=AssertionError("snapshot must not be read"))

        result = generate_twodmap_structured_answer(
            api_key="secret",
            message="4象限って何？",
            completion=completion,
            snapshotter=snapshotter,
        )

        self.assertEqual(result["answer_mode"], "twodmap_general_guidance")
        self.assertIn("横軸", result["answer"])
        self.assertIn("因果効果", result["answer"])
        completion.assert_not_called()
        snapshotter.assert_not_called()

    def test_result_scoped_axis_question_uses_capability_facts(self) -> None:
        snapshot = _snapshot()
        result = generate_twodmap_structured_answer(
            api_key="secret",
            message="水戸市の人口増減率の軸の意味を教えて",
            current_region="水戸市",
            current_target="人口増減率",
            completion=_answer(
                "水戸市の横軸は説明変数の標準化値、縦軸は人口増減率に対する寄与度です。"
            ),
            snapshotter=lambda: snapshot,
            current_version=lambda: context_version_for_snapshot(snapshot),
        )

        self.assertEqual(result["answer_mode"], "twodmap_structured")
        self.assertIn("4象限の軸", result["citations"][0]["label"])

    def test_region_after_feature_topic_is_resolved_from_known_regions(self) -> None:
        snapshot = _snapshot()
        result = generate_twodmap_structured_answer(
            api_key="secret",
            message="住宅は水戸市のどの象限ですか？",
            current_region="水戸市",
            current_target="人口増減率",
            completion=_answer("水戸市の住宅は強み×機会です。"),
            snapshotter=lambda: snapshot,
            current_version=lambda: context_version_for_snapshot(snapshot),
        )

        self.assertEqual(result["answer_mode"], "twodmap_structured")
        self.assertIn("住宅", result["answer"])

    def test_axis_summary_is_grounded(self) -> None:
        snapshot = _snapshot()
        result = generate_twodmap_structured_answer(
            api_key="secret",
            message="水戸市の人口増減率の軸と境界の意味を教えて",
            current_region="水戸市",
            current_target="人口増減率",
            completion=_answer(
                "水戸市の横軸は説明変数の標準化値、縦軸は人口増減率に対する寄与度です。"
            ),
            snapshotter=lambda: snapshot,
            current_version=lambda: context_version_for_snapshot(snapshot),
        )

        self.assertEqual(result["answer_mode"], "twodmap_structured")
        self.assertEqual(result["omitted_claim_count"], 0)
        self.assertIn("4象限の軸", result["citations"][0]["label"])

    def test_quadrant_alias_returns_matching_feature(self) -> None:
        snapshot = _snapshot()
        result = generate_twodmap_structured_answer(
            api_key="secret",
            message="右上にある説明変数を教えて",
            current_region="水戸市",
            current_target="人口増減率",
            completion=_answer("水戸市の説明変数は住宅で、強み×機会にあります。"),
            snapshotter=lambda: snapshot,
            current_version=lambda: context_version_for_snapshot(snapshot),
        )

        self.assertIn("住宅", result["answer"])
        self.assertIn("強み×機会", result["answer"])
        self.assertEqual(result["omitted_claim_count"], 0)

    def test_feature_position_requires_coordinate_units(self) -> None:
        snapshot = _snapshot()
        for text, accepted in (
            (
                f"水戸市の説明変数は住宅です。横軸は1.0{X_UNIT}、縦軸は0.3{Y_UNIT}で、強み×機会です。",
                True,
            ),
            ("水戸市の説明変数は住宅で、横軸は1.0、縦軸は0.3です。", False),
        ):
            with self.subTest(text=text):
                result = generate_twodmap_structured_answer(
                    api_key="secret",
                    message="住宅はどの象限ですか？",
                    current_region="水戸市",
                    current_target="人口増減率",
                    completion=_answer(text),
                    snapshotter=lambda: snapshot,
                    current_version=lambda: context_version_for_snapshot(snapshot),
                )
                self.assertEqual(result["omitted_claim_count"], 0 if accepted else 1)

    def test_wrong_quadrant_is_removed(self) -> None:
        snapshot = _snapshot()
        result = generate_twodmap_structured_answer(
            api_key="secret",
            message="住宅はどの象限ですか？",
            current_region="水戸市",
            current_target="人口増減率",
            completion=_answer("水戸市の説明変数は住宅で、弱み×脅威にあります。"),
            snapshotter=lambda: snapshot,
            current_version=lambda: context_version_for_snapshot(snapshot),
        )
        self.assertEqual(result["omitted_claim_count"], 1)

    def test_dominant_component_is_grounded_by_twodmap_fact(self) -> None:
        snapshot = _snapshot()
        result = generate_twodmap_structured_answer(
            api_key="secret",
            message="住宅はどの象限ですか？",
            current_region="水戸市",
            current_target="人口増減率",
            completion=_answer("水戸市の説明変数は住宅で、最寄与主成分はPC1です。"),
            snapshotter=lambda: snapshot,
            current_version=lambda: context_version_for_snapshot(snapshot),
        )
        self.assertEqual(result["omitted_claim_count"], 0)
        self.assertIn("PC1", result["answer"])

    def test_region_after_topic_particle_is_grounded(self) -> None:
        snapshot = _snapshot()
        result = generate_twodmap_structured_answer(
            api_key="secret",
            message="住宅はどの象限ですか？",
            current_region="水戸市",
            current_target="人口増減率",
            completion=_answer("住宅は水戸市において強み×機会の象限に位置しています。"),
            snapshotter=lambda: snapshot,
            current_version=lambda: context_version_for_snapshot(snapshot),
        )
        self.assertEqual(result["omitted_claim_count"], 0)
        self.assertIn("水戸市", result["answer"])

    def test_twodmap_target_and_feature_must_match_cited_fact(self) -> None:
        snapshot = _snapshot()
        result = generate_twodmap_structured_answer(
            api_key="secret",
            message="住宅はどの象限ですか？",
            current_region="水戸市",
            current_target="人口増減率",
            completion=_answer("水戸市の社会増減率において、所得が強み×機会にあります。"),
            snapshotter=lambda: snapshot,
            current_version=lambda: context_version_for_snapshot(snapshot),
        )
        self.assertEqual(result["omitted_claim_count"], 1)

    def test_unknown_subject_returns_specific_clarification_without_llm(self) -> None:
        snapshot = _snapshot()
        completion = Mock(side_effect=AssertionError("LLM must not run"))
        result = generate_twodmap_structured_answer(
            api_key="secret",
            message="この結果について質問したい",
            current_region="水戸市",
            current_target="人口増減率",
            completion=completion,
            snapshotter=lambda: snapshot,
        )
        self.assertEqual(result["answer_mode"], "twodmap_clarification")
        self.assertIn("軸・象限・説明変数", result["answer"])
        completion.assert_not_called()

    def test_missing_prerequisite_is_explicit(self) -> None:
        snapshot = _snapshot()
        snapshot.impact_result = None
        completion = Mock(side_effect=AssertionError("LLM must not run"))
        result = generate_twodmap_structured_answer(
            api_key="secret",
            message="住宅はどの象限ですか？",
            current_region="水戸市",
            current_target="人口増減率",
            completion=completion,
            snapshotter=lambda: snapshot,
        )
        self.assertIn("前提が未実行", result["answer"])
        completion.assert_not_called()


if __name__ == "__main__":
    unittest.main()
