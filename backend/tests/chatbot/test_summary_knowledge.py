from __future__ import annotations

import unittest
from dataclasses import FrozenInstanceError

from app.services.chatbot.planner.summary_knowledge import (
    SUMMARY_KNOWLEDGE,
    classify_summary_strong_knowledge_topic,
    classify_summary_weak_knowledge_topic,
    resolve_summary_knowledge,
)


class SummaryKnowledgeTest(unittest.TestCase):
    def test_four_explicit_general_questions_have_strong_topics(self) -> None:
        questions = {
            "report": "まとめレポートとは何ですか？",
            "provenance": "レポートの根拠は何ですか？",
            "policy": "施策の位置付けは何ですか？",
            "cross_screen": "画面横断の比較はできますか？",
        }
        for topic, question in questions.items():
            with self.subTest(topic=topic):
                self.assertEqual(classify_summary_strong_knowledge_topic(question), topic)
                self.assertEqual(resolve_summary_knowledge(topic).topic, {
                    "report": "まとめレポート",
                    "provenance": "レポートの根拠",
                    "policy": "施策の位置付け",
                    "cross_screen": "画面横断の比較",
                }[topic])

    def test_individual_result_questions_do_not_take_strong_path(self) -> None:
        questions = {
            "report": "このレポートの2番目の項目を説明して",
            "provenance": "水戸市のレポートの根拠の値は？",
            "policy": "このレポートの2番目の施策は効く？",
            "cross_screen": "画面横断の比較で選択した指標の値は？",
        }
        for topic, question in questions.items():
            with self.subTest(topic=topic):
                self.assertIsNone(classify_summary_strong_knowledge_topic(question))
                self.assertIsNotNone(classify_summary_weak_knowledge_topic(question))

    def test_ambiguous_terms_are_weak_only(self) -> None:
        questions = {
            "report": "まとめを教えて",
            "provenance": "根拠を教えて",
            "policy": "施策について教えて",
            "cross_screen": "画面間の単位を教えて",
        }
        for topic, question in questions.items():
            with self.subTest(topic=topic):
                self.assertIsNone(classify_summary_strong_knowledge_topic(question))
                self.assertEqual(classify_summary_weak_knowledge_topic(question), topic)

    def test_unrelated_question_and_unknown_topic(self) -> None:
        self.assertIsNone(classify_summary_strong_knowledge_topic("こんにちは"))
        self.assertIsNone(classify_summary_weak_knowledge_topic("こんにちは"))
        with self.assertRaisesRegex(ValueError, "unsupported Summary knowledge topic"):
            resolve_summary_knowledge("missing")

    def test_entries_are_immutable_and_explain_limits_without_data(self) -> None:
        self.assertEqual(set(SUMMARY_KNOWLEDGE), {
            "report", "provenance", "policy", "cross_screen",
        })
        forbidden = ("強み", "弱み", "機会", "脅威", "SWOT", "水戸市", "日立市")
        for topic, entry in SUMMARY_KNOWLEDGE.items():
            with self.subTest(topic=topic):
                answer = " ".join((entry.topic, entry.explanation, *entry.checkpoints))
                self.assertTrue(entry.explanation)
                self.assertTrue(entry.checkpoints)
                self.assertFalse(any(word in answer for word in forbidden))
                self.assertNotRegex(answer, r"\d+(?:%|人|位|件)")
                with self.assertRaises(FrozenInstanceError):
                    entry.topic = "changed"  # type: ignore[misc]

        self.assertIn("数値", SUMMARY_KNOWLEDGE["report"].explanation)
        self.assertIn("限りません", SUMMARY_KNOWLEDGE["provenance"].explanation)
        self.assertIn("保証しません", SUMMARY_KNOWLEDGE["policy"].explanation)
        self.assertIn("単位", SUMMARY_KNOWLEDGE["cross_screen"].explanation)
