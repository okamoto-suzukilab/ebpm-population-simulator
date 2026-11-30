from __future__ import annotations

import os
import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

from app.services.chatbot import chat
from app.services.chatbot.chat import generate_chat_answer
from app.services.chatbot.router import route_intent


SUMMARY_ANSWER = (
    "まとめ画面のチャットは、現在は各分析結果の読み方の案内にのみ対応しています。"
    "個別の数値は、現状把握・重回帰分析・4象限分析・シミュレーションの各タブで質問してください。"
)


class SummaryFallbackTest(unittest.TestCase):
    def setUp(self) -> None:
        flag = patch.dict(os.environ, {"CHATBOT_AGENT_ENABLED": "false"})
        flag.start()
        self.addCleanup(flag.stop)

    def test_analysis_intents_return_fixed_contract_without_accessing_saved_result(self) -> None:
        questions = {
            "analysis_interpretation": "水戸市の結果を解釈して",
            "comparison": "水戸市と日立市を比較して",
            "simulation": "水戸市の人口を増やしたらどうなるかシミュレーションして",
            "unknown": "こんにちは",
        }
        for intent, message in questions.items():
            with self.subTest(intent=intent):
                self.assertEqual(route_intent(message, "summary").intent, intent)
                with (
                    patch.dict(os.environ, {"SUMMARY_STRUCTURED_CHAT_ENABLED": "false"}),
                    patch.object(chat, "OpenAI") as client,
                    patch.object(chat, "get_stored_simulation_result") as saved_result,
                    patch.object(chat, "assemble_analysis_context") as analysis_context,
                ):
                    response = generate_chat_answer(
                        "key", message,
                        ui_context={"screen": "  SUMMARY  ", "region": "日立市"},
                    )
                self.assertEqual(response, {
                    "answer": SUMMARY_ANSWER,
                    "sources": [],
                    "citations": [],
                    "caveats": ["summary_not_supported"],
                    "suggested_questions": [],
                    "answer_mode": "summary_unavailable",
                    "context_version": None,
                })
                client.assert_not_called()
                saved_result.assert_not_called()
                analysis_context.assert_not_called()

    def test_manual_and_troubleshooting_keep_manual_rag(self) -> None:
        questions = {
            "manual/how_to": "使い方を教えて",
            "troubleshooting": "画面が動かない",
        }
        for intent, message in questions.items():
            with self.subTest(intent=intent):
                self.assertEqual(route_intent(message, "summary").intent, intent)
                completion = SimpleNamespace(choices=[SimpleNamespace(
                    message=SimpleNamespace(content="マニュアルの回答")
                )])
                client = Mock()
                client.chat.completions.create.return_value = completion
                with (
                    patch.dict(os.environ, {"SUMMARY_STRUCTURED_CHAT_ENABLED": "false"}),
                    patch.object(chat, "OpenAI", return_value=client) as create_client,
                    patch.object(chat, "_embed_query", return_value=[1.0]),
                    patch.object(chat, "_search", return_value=[{
                        "source": "manual", "text": "案内",
                    }]) as search_index,
                ):
                    response = generate_chat_answer("key", message, ui_context={"screen": "summary"})
                create_client.assert_called_once_with(api_key="key")
                search_index.assert_called_once()
                client.chat.completions.create.assert_called_once()
                self.assertEqual(response["answer"], "マニュアルの回答")
                self.assertEqual(response["answer_mode"], intent)
                self.assertEqual(response["sources"], ["manual"])

    def test_out_of_scope_keeps_existing_fixed_answer(self) -> None:
        with patch.dict(os.environ, {"SUMMARY_STRUCTURED_CHAT_ENABLED": "false"}), patch.object(chat, "OpenAI") as client:
            response = generate_chat_answer(
                "key", "明日の天気を教えて", ui_context={"screen": "summary"},
            )
        self.assertEqual(response["answer_mode"], "out_of_scope")
        self.assertIn("資料に記載がありません", response["answer"])
        client.assert_not_called()
