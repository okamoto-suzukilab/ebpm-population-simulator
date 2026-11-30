from __future__ import annotations

import unittest

from app.services.chatbot.planner.capabilities import DEFAULT_CAPABILITY_REGISTRY
from app.services.chatbot.planner.pca_knowledge import (
    PCA_KNOWLEDGE_ASPECTS,
    PCA_KNOWLEDGE_PLANNER_GUIDE,
    classify_pca_knowledge_question,
    resolve_pca_knowledge,
)


class PcaKnowledgeTest(unittest.TestCase):
    def test_catalog_and_capability_contract_have_identical_aspects(self) -> None:
        capability = DEFAULT_CAPABILITY_REGISTRY.get("get_pca_interpretation_guidance")

        self.assertIsNotNone(capability)
        self.assertEqual(capability.accepted_aspects, PCA_KNOWLEDGE_ASPECTS)
        self.assertGreaterEqual(len(PCA_KNOWLEDGE_ASPECTS), 20)

    def test_every_supported_aspect_resolves_to_bounded_complete_record(self) -> None:
        for aspect in PCA_KNOWLEDGE_ASPECTS:
            with self.subTest(aspect=aspect):
                record = resolve_pca_knowledge((aspect,)).to_record()
                self.assertEqual(set(record), {"topic", "explanation", "checkpoints"})
                self.assertTrue(record["topic"])
                self.assertTrue(record["explanation"])
                self.assertGreaterEqual(len(record["checkpoints"]), 3)
                self.assertLessEqual(len(record["checkpoints"]), 12)

    def test_alias_returns_same_variable_overlap_knowledge(self) -> None:
        alias = resolve_pca_knowledge(("shared_variables",))
        canonical = resolve_pca_knowledge(("variable_overlap",))

        self.assertEqual(alias, canonical)

    def test_multiple_aspects_are_composed_without_duplicate_checkpoints(self) -> None:
        entry = resolve_pca_knowledge(("labeling_guidance", "sign_indeterminacy"))

        self.assertIn("主成分ラベル", entry.topic)
        self.assertIn("符号", entry.topic)
        self.assertEqual(len(entry.checkpoints), len(set(entry.checkpoints)))
        self.assertLessEqual(len(entry.checkpoints), 12)

    def test_unknown_or_empty_aspect_is_rejected(self) -> None:
        with self.assertRaisesRegex(ValueError, "required"):
            resolve_pca_knowledge(())
        with self.assertRaisesRegex(ValueError, "unsupported"):
            resolve_pca_knowledge(("invented_aspect",))

    def test_planner_guide_covers_high_risk_and_quality_topics(self) -> None:
        for aspect in (
            "causality_limitation",
            "outlier_sensitivity",
            "sample_size_stability",
            "missing_data_effect",
            "result_stability",
        ):
            self.assertIn(aspect, PCA_KNOWLEDGE_PLANNER_GUIDE)

    def test_common_user_questions_are_classified_without_model_guessing(self) -> None:
        cases = (
            ("主成分のラベル付において違和感があります", "labeling_guidance"),
            ("主成分分析の結果をどのように解釈すればよい？", "general_interpretation"),
            ("各主成分には同じ説明変数が入るの？", "variable_overlap"),
            ("主成分の符号が反転するのはなぜ？", "sign_indeterminacy"),
            ("主成分分析の寄与率とは何ですか？", "variance_ratio_definition"),
            ("外れ値があるとPCAにどう影響する？", "outlier_sensitivity"),
            ("欠損値がある場合はどうなる？", "missing_data_effect"),
            ("PCAで因果関係まで分かりますか？", "causality_limitation"),
        )
        for question, expected in cases:
            with self.subTest(question=question):
                self.assertEqual(classify_pca_knowledge_question(question), expected)

    def test_result_specific_component_question_stays_with_model_planner(self) -> None:
        self.assertIsNone(classify_pca_knowledge_question("PC1の寄与率とラベルを教えて"))


if __name__ == "__main__":
    unittest.main()
