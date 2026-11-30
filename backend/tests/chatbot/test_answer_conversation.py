from __future__ import annotations

import unittest

from app.services.chatbot.answer.conversation import read_conversation_context
from app.services.chatbot.answer.models import ChatTurn


class AnswerConversationTest(unittest.TestCase):
    def test_reads_only_the_last_assistant_turn(self) -> None:
        context = read_conversation_context((
            ChatTurn("assistant", "〈住宅〉について、変更量は10%です。"),
            ChatTurn("user", "別の話"),
            ChatTurn("assistant", "〈所得〉について、どの内容を確認しますか？"),
        ))

        self.assertTrue(context.previous_was_clarification)
        self.assertEqual(context.previous_subject, "所得")

    def test_user_authored_subject_is_not_inherited(self) -> None:
        context = read_conversation_context((
            ChatTurn("assistant", "通常の回答です。"),
            ChatTurn("user", "〈住宅〉について、教えて"),
        ))

        self.assertFalse(context.previous_was_clarification)
        self.assertIsNone(context.previous_subject)


class OverviewClarificationMarkerTest(unittest.TestCase):
    def test_overview_clarification_phrases_are_recognised(self) -> None:
        for content in ("水戸市について、どの指標の値を確認しますか？", "比較地域を選択してください。"):
            with self.subTest(content=content):
                context = read_conversation_context((ChatTurn("assistant", content),))

                self.assertTrue(context.previous_was_clarification)

    def test_summary_clarification_phrases_are_recognised(self) -> None:
        for content in (
            "現状把握画面で地域を選択してください。",
            "重回帰分析画面で目的変数を確認してください。",
            "データ読み込み画面でファイルをアップロードしてください。",
        ):
            with self.subTest(content=content):
                context = read_conversation_context((ChatTurn("assistant", content),))
                self.assertTrue(context.previous_was_clarification)


if __name__ == "__main__":
    unittest.main()
