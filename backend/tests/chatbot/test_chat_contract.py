from __future__ import annotations

import unittest
import os
from types import SimpleNamespace
from unittest.mock import Mock, patch

from fastapi import HTTPException
from openai import OpenAIError

from app.api.routes import chat as chat_route
from app.api.routes.chat import ChatRequest, ChatTurn
from app.services.chatbot.context import AnalysisSnapshot
from app.services.chatbot.evidence import AnalysisEvidence, AnalysisEvidencePack
from app.services.chatbot import chat
from app.services.chatbot.chat import generate_chat_answer
from app.services.llm.errors import LLMErrorKind, LLMServiceError


class ChatContractTest(unittest.TestCase):
    def setUp(self) -> None:
        flag = patch.dict(os.environ, {"CHATBOT_AGENT_ENABLED": "false"})
        flag.start()
        self.addCleanup(flag.stop)

    def test_simulation_pipeline_maps_embedding_authentication_error(self) -> None:
        class AuthenticationError(OpenAIError):
            pass

        with (
            patch.object(chat, "answer_question", side_effect=AuthenticationError("private")),
            patch.object(chat, "snapshot_analysis_state"),
            patch.object(chat, "OpenAI"),
        ):
            with self.assertRaises(LLMServiceError) as raised:
                generate_chat_answer(
                    "secret",
                    "要因分解の図の見方は？",
                    ui_context={
                        "screen": "simulation",
                        "region": "水戸市",
                        "target": "人口増減率",
                    },
                )

        self.assertEqual(raised.exception.kind, LLMErrorKind.AUTHENTICATION)
        self.assertNotIn("private", str(raised.exception))

    def test_history_default_is_not_shared(self) -> None:
        first = ChatRequest(api_key="key", message="one")
        second = ChatRequest(api_key="key", message="two")
        first.history.append(ChatTurn(role="user", content="x"))
        self.assertEqual(second.history, [])

    def test_out_of_scope_returns_compatible_response_without_api_call(self) -> None:
        response = generate_chat_answer("not-used", "明日の天気を教えて")
        self.assertIn("answer", response)
        self.assertEqual(response["sources"], [])
        self.assertEqual(response["answer_mode"], "out_of_scope")

    def test_analysis_question_without_ui_selection_asks_for_context(self) -> None:
        response = generate_chat_answer("not-used", "この分析結果を解釈して")
        self.assertIn("画面と地域", response["answer"])
        self.assertEqual(response["sources"], [])

    def test_legacy_overview_comparison_keeps_fixed_answer_when_flag_is_off(self) -> None:
        with patch.dict(os.environ, {"OVERVIEW_STRUCTURED_CHAT_ENABLED": "false"}):
            response = generate_chat_answer(
                "not-used",
                "水戸市と比較して",
                ui_context={"screen": "overview", "region": "水戸市"},
            )
        self.assertIn("まだ対応していません", response["answer"])
        self.assertEqual(response["answer_mode"], "comparison")

    def test_overview_screen_uses_answer_pipeline_by_default(self) -> None:
        result = SimpleNamespace(to_response=lambda: {"answer": "ok"})
        with (
            patch.dict(os.environ, {"OVERVIEW_STRUCTURED_CHAT_ENABLED": "true"}, clear=False),
            patch.object(chat, "answer_question", return_value=result) as answer_mock,
            patch.object(chat, "snapshot_analysis_state"),
            patch.object(chat, "OpenAI"),
        ):
            response = generate_chat_answer("secret", "人口増減率の偏差値は？", ui_context={
                "screen": "overview", "region": "水戸市", "compare_region": "日立市",
            })
        self.assertEqual(response, {"answer": "ok"})
        self.assertEqual(answer_mock.call_args.kwargs["ui_context"].compare_region, "日立市")

    def test_overview_structured_answer_has_rollback_flag(self) -> None:
        with (
            patch.dict(os.environ, {"OVERVIEW_STRUCTURED_CHAT_ENABLED": "false"}),
            patch.object(chat, "answer_question") as answer_mock,
        ):
            generate_chat_answer("not-used", "水戸市と比較して", ui_context={
                "screen": "overview", "region": "水戸市",
            })
        answer_mock.assert_not_called()

    def test_summary_uses_pipeline_by_default_and_preserves_ui_scope(self) -> None:
        result = SimpleNamespace(to_response=lambda: {"answer": "ok", "answer_mode": "summary_structured"})
        with (
            patch.dict(os.environ, {"SUMMARY_STRUCTURED_CHAT_ENABLED": "true"}),
            patch.object(chat, "answer_question", return_value=result) as answer_mock,
            patch.object(chat, "snapshot_analysis_state"),
            patch.object(chat, "OpenAI"),
        ):
            response = generate_chat_answer("secret", "未確認の分析は？", ui_context={
                "screen": "summary", "region": "水戸市", "target": "人口増減率",
            })
        self.assertEqual(response["answer_mode"], "summary_structured")
        self.assertEqual(answer_mock.call_args.kwargs["ui_context"].region, "水戸市")
        self.assertEqual(answer_mock.call_args.kwargs["ui_context"].target, "人口増減率")

    def test_summary_flag_off_keeps_legacy_response(self) -> None:
        with (
            patch.dict(os.environ, {"SUMMARY_STRUCTURED_CHAT_ENABLED": "false"}),
            patch.object(chat, "answer_question") as answer_mock,
        ):
            response = generate_chat_answer("secret", "未確認の分析は？",
                                            ui_context={"screen": "summary", "region": "水戸市"})
        self.assertEqual(response["answer_mode"], "summary_unavailable")
        answer_mock.assert_not_called()

    def test_cross_screen_question_routes_to_summary_with_original_scope(self) -> None:
        result = SimpleNamespace(to_response=lambda: {"answer": "ok", "answer_mode": "cross_screen_structured"})
        with (
            patch.dict(os.environ, {"SUMMARY_STRUCTURED_CHAT_ENABLED": "true"}),
            patch.object(chat, "answer_question", return_value=result) as answer_mock,
            patch.object(chat, "snapshot_analysis_state"),
            patch.object(chat, "OpenAI"),
        ):
            response = generate_chat_answer("secret", "重回帰の係数と合わせるとどう読める？",
                ui_context={"screen": "twodmap", "region": "水戸市", "target": "人口増減率",
                            "compare_region": "日立市"})
        kwargs = answer_mock.call_args.kwargs
        self.assertEqual(response["answer_mode"], "cross_screen_structured")
        self.assertEqual(kwargs["ui_context"], chat.UiContext("summary", "水戸市", "人口増減率", "日立市"))
        self.assertEqual(kwargs["cross_screen_from"], "twodmap")
        self.assertEqual(kwargs["referenced_screens"], ("impact",))

    def test_cross_screen_flag_off_and_operation_question_do_not_reroute(self) -> None:
        for flag, question in (("false", "重回帰の係数と合わせるとどう読める？"),
                               ("true", "重回帰分析の使い方を教えて")):
            with self.subTest(flag=flag, question=question):
                with (
                    patch.dict(os.environ, {"SUMMARY_STRUCTURED_CHAT_ENABLED": flag}),
                    patch.object(chat, "answer_question") as answer_mock,
                    patch.object(chat, "_embed_query", return_value=[1.0]),
                    patch.object(chat, "_search", return_value=[]),
                    patch.object(chat, "OpenAI"),
                ):
                    generate_chat_answer("secret", question,
                                         ui_context={"screen": "twodmap", "region": "水戸市"})
                    answer_mock.assert_not_called()

    def test_overview_comparison_without_data_asks_for_upload(self) -> None:
        # data_processor のグローバル状態は他のテストが書き換えうるので、空の snapshot に固定する。
        with (
            patch.dict(os.environ, {"OVERVIEW_STRUCTURED_CHAT_ENABLED": "true"}),
            patch.object(chat, "snapshot_analysis_state",
                         return_value=AnalysisSnapshot(None, None, None, None, {}, None)),
        ):
            response = generate_chat_answer("secret", "水戸市と比較して", ui_context={
                "screen": "overview", "region": "水戸市",
            })

        self.assertEqual(response["answer_mode"], "overview_clarification")
        self.assertIn("アップロード", response["answer"])

    def test_unknown_citation_in_generated_answer_is_rejected(self) -> None:
        fact = AnalysisEvidence(
            "水戸市", "人口増減率", "値", 0.1, "coefficient", "impact.value",
            "因果効果ではない", "v1",
        )
        pack = AnalysisEvidencePack("v1", "水戸市", "impact", (("impact", "ready"),), (fact,))
        llm_response = SimpleNamespace(
            choices=[SimpleNamespace(message=SimpleNamespace(content="説明です。[analysis:does-not-exist]"))]
        )
        client = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=lambda **_: llm_response)))
        with (
            patch.dict(os.environ, {"IMPACT_STRUCTURED_CHAT_ENABLED": "false"}),
            patch.object(chat, "assemble_analysis_context", return_value=pack),
            patch.object(chat, "OpenAI", return_value=client),
            patch.object(chat, "_embed_query", return_value=[1.0, 0.0]),
            patch.object(chat, "_search", return_value=[]),
        ):
            response = generate_chat_answer(
                "key", "水戸市の人口への影響を解釈して",
                ui_context={"screen": "impact", "region": "水戸市", "target": "人口増減率"},
            )

        self.assertIn("表示を控えました", response["answer"])
        self.assertIn("unknown_citation", response["caveats"])
        self.assertEqual(response["citations"], [])

    def test_analysis_citation_keeps_id_and_uses_user_facing_label(self) -> None:
        fact = AnalysisEvidence(
            "水戸市", "人口増減率", "値", 0.1, "coefficient", "impact.value",
            "因果効果ではない", "v1",
        )
        pack = AnalysisEvidencePack("v1", "水戸市", "impact", (("impact", "ready"),), (fact,))
        llm_response = SimpleNamespace(
            choices=[
                SimpleNamespace(
                    message=SimpleNamespace(content="説明です。[analysis:impact.value]")
                )
            ]
        )
        client = SimpleNamespace(
            chat=SimpleNamespace(completions=SimpleNamespace(create=lambda **_: llm_response))
        )
        with (
            patch.dict(os.environ, {"IMPACT_STRUCTURED_CHAT_ENABLED": "false"}),
            patch.object(chat, "assemble_analysis_context", return_value=pack),
            patch.object(chat, "OpenAI", return_value=client),
            patch.object(chat, "_embed_query", return_value=[1.0, 0.0]),
            patch.object(chat, "_search", return_value=[]),
        ):
            response = generate_chat_answer(
                "key", "水戸市の人口への影響を解釈して",
                ui_context={"screen": "impact", "region": "水戸市", "target": "人口増減率"},
            )

        self.assertEqual(
            response["citations"],
            [{"id": "analysis:impact.value", "label": "重回帰分析の結果 / 水戸市"}],
        )

    def test_impact_screen_uses_structured_answer_by_default(self) -> None:
        expected = {"answer": "structured", "answer_mode": "impact_structured"}
        with patch.object(
            chat,
            "generate_impact_structured_answer",
            return_value=expected,
        ) as generator:
            response = generate_chat_answer(
                "key",
                "転入率で係数が大きい説明変数を教えて",
                history=[{"role": "user", "content": "前の質問"}],
                ui_context={"screen": "impact", "region": "水戸市", "target": "転入率"},
            )

        self.assertIs(response, expected)
        generator.assert_called_once_with(
            api_key="key",
            message="転入率で係数が大きい説明変数を教えて",
            current_region="水戸市",
            current_target="転入率",
            history=({"role": "user", "content": "前の質問"},),
        )

    def test_impact_structured_answer_has_rollback_flag(self) -> None:
        with (
            patch.dict(os.environ, {"IMPACT_STRUCTURED_CHAT_ENABLED": "false"}),
            patch.object(chat, "generate_impact_structured_answer") as structured,
            patch.object(chat, "assemble_analysis_context") as legacy,
        ):
            legacy.return_value = AnalysisEvidencePack(
                "v1", "水戸市", "impact", (("impact", "missing"),), ()
            )
            response = generate_chat_answer(
                "key",
                "転入率の結果を解釈して",
                ui_context={"screen": "impact", "region": "水戸市", "target": "転入率"},
            )

        structured.assert_not_called()
        legacy.assert_called_once()
        self.assertIn("未実行", response["answer"])

    def test_twodmap_screen_uses_structured_answer_by_default(self) -> None:
        expected = {"answer": "structured", "answer_mode": "twodmap_structured"}
        with patch.object(
            chat,
            "generate_twodmap_structured_answer",
            return_value=expected,
        ) as generator:
            response = generate_chat_answer(
                "key",
                "住宅はどの象限ですか？",
                history=[{"role": "user", "content": "前の質問"}],
                ui_context={"screen": "twodmap", "region": "水戸市", "target": "人口増減率"},
            )

        self.assertIs(response, expected)
        generator.assert_called_once_with(
            api_key="key",
            message="住宅はどの象限ですか？",
            current_region="水戸市",
            current_target="人口増減率",
            history=({"role": "user", "content": "前の質問"},),
        )

    def test_twodmap_screen_does_not_capture_comparison_route(self) -> None:
        with patch.object(chat, "generate_twodmap_structured_answer") as structured:
            response = generate_chat_answer(
                "key",
                "水戸市とつくば市を比較して",
                ui_context={"screen": "twodmap", "region": "水戸市", "target": "人口増減率"},
            )

        structured.assert_not_called()
        self.assertEqual(response["answer_mode"], "comparison")
        self.assertIn("まだ対応していません", response["answer"])

    def test_twodmap_screen_does_not_capture_simulation_route(self) -> None:
        empty_pack = AnalysisEvidencePack(
            "v1", "水戸市", "twodmap", (("twodmap", "missing"),), ()
        )
        with (
            patch.object(chat, "generate_twodmap_structured_answer") as structured,
            patch.object(chat, "get_stored_simulation_result", return_value=None),
            patch.object(chat, "assemble_analysis_context", return_value=empty_pack),
        ):
            response = generate_chat_answer(
                "key",
                "シミュレーション結果を説明して",
                ui_context={"screen": "twodmap", "region": "水戸市", "target": "人口増減率"},
            )

        structured.assert_not_called()
        self.assertEqual(response["answer_mode"], "simulation")
        self.assertIn("未実行", response["answer"])

    def test_twodmap_structured_answer_has_rollback_flag(self) -> None:
        with (
            patch.dict(os.environ, {"TWODMAP_STRUCTURED_CHAT_ENABLED": "false"}),
            patch.object(chat, "generate_twodmap_structured_answer") as structured,
            patch.object(chat, "assemble_analysis_context") as legacy,
        ):
            legacy.return_value = AnalysisEvidencePack(
                "v1", "水戸市", "twodmap", (("impact", "missing"),), ()
            )
            response = generate_chat_answer(
                "key",
                "住宅の象限を解釈して",
                ui_context={"screen": "twodmap", "region": "水戸市", "target": "人口増減率"},
            )

        structured.assert_not_called()
        legacy.assert_called_once()
        self.assertIn("未実行", response["answer"])

    def test_simulation_screen_uses_structured_answer_by_default(self) -> None:
        expected = {"answer": "structured", "answer_mode": "simulation_structured"}
        generated = Mock()
        generated.to_response.return_value = expected
        with (
            patch.object(chat, "answer_question", return_value=generated) as generator,
            patch.object(chat, "snapshot_analysis_state") as snapshotter,
            patch.object(chat, "OpenAI"),
        ):
            response = generate_chat_answer(
                "key",
                "変更前と変更後の予測値を教えて",
                history=[{"role": "user", "content": "前の質問"}],
                ui_context={"screen": "simulation", "region": "水戸市", "target": "人口増減率"},
            )

        self.assertIs(response, expected)
        kwargs = generator.call_args.kwargs
        self.assertEqual(kwargs["question"], "変更前と変更後の予測値を教えて")
        self.assertEqual(kwargs["ui_context"].screen, "simulation")
        self.assertEqual(kwargs["history"][0].content, "前の質問")
        self.assertIs(kwargs["analysis_snapshot"], snapshotter.return_value)

    def test_simulation_screen_sends_comparison_to_the_single_pipeline(self) -> None:
        generated = Mock()
        generated.to_response.return_value = {"answer": "範囲外", "answer_mode": "out_of_scope"}
        with (
            patch.object(chat, "answer_question", return_value=generated) as pipeline,
            patch.object(chat, "snapshot_analysis_state"),
            patch.object(chat, "OpenAI"),
        ):
            response = generate_chat_answer(
                "key",
                "水戸市と日立市を比較して",
                ui_context={"screen": "simulation", "region": "水戸市", "target": "人口増減率"},
            )

        pipeline.assert_called_once()
        self.assertEqual(response["answer_mode"], "out_of_scope")

    def test_simulation_structured_answer_has_rollback_flag(self) -> None:
        empty_pack = AnalysisEvidencePack(
            "v1", "水戸市", "simulation", (("simulation", "missing"),), ()
        )
        with (
            patch.dict(os.environ, {"SIMULATION_STRUCTURED_CHAT_ENABLED": "false"}),
            patch.object(chat, "generate_simulation_structured_answer") as structured,
            patch.object(chat, "get_stored_simulation_result", return_value=None),
            patch.object(chat, "assemble_analysis_context", return_value=empty_pack),
        ):
            response = generate_chat_answer(
                "key",
                "シミュレーション結果を説明して",
                ui_context={"screen": "simulation", "region": "水戸市", "target": "人口増減率"},
            )

        structured.assert_not_called()
        self.assertIn("未実行", response["answer"])

    def test_chat_route_maps_authentication_error_without_provider_details(self) -> None:
        request = ChatRequest(api_key="secret", message="質問")
        with patch.object(
            chat_route,
            "generate_chat_answer",
            side_effect=LLMServiceError(LLMErrorKind.AUTHENTICATION),
        ):
            with self.assertRaises(HTTPException) as raised:
                chat_route.chat_endpoint(request)

        self.assertEqual(raised.exception.status_code, 401)
        self.assertNotIn("secret", raised.exception.detail)


if __name__ == "__main__":
    unittest.main()
