from __future__ import annotations

import copy
import json
import unittest
from unittest.mock import Mock, patch

from app.services.chatbot.answer import ChatTurn, UiContext, answer
from app.services.chatbot.context import AnalysisSnapshot, context_version_for_snapshot
from app.services.llm.client import CompletionResult
from backend.tests.chatbot.test_simulation_capabilities import impact_result
from backend.tests.chatbot.test_simulation_structured_chat import _current_result, _snapshot
from backend.tests.chatbot.test_summary_structured_chat import _answer_completion, _snapshot as _summary_snapshot


class RaisingObserver:
    def observe(self, *args, **kwargs):
        raise RuntimeError("telemetry unavailable")


class RecordingObserver:
    def __init__(self) -> None:
        self.running = False
        self.attributes = None

    def observe(self, *args, **kwargs):
        self.running = True
        result = kwargs["operation"]()
        self.attributes = dict(kwargs["attributes"])
        self.running = False
        return result


class AnswerPipelineTest(unittest.TestCase):
    def setUp(self) -> None:
        self.snapshot = _snapshot()
        self.snapshot = self.snapshot.__class__(
            dataframe=self.snapshot.dataframe,
            cause_dataframe=self.snapshot.cause_dataframe,
            pca_result=self.snapshot.pca_result,
            pca_components_count=self.snapshot.pca_components_count,
            pca_labels=self.snapshot.pca_labels,
            impact_result=impact_result(),
        )
        self.result = _current_result(self.snapshot)
        self.context = UiContext("simulation", "水戸市", "人口増減率")

    def call(self, question: str, **kwargs):
        return answer(
            question=question,
            history=kwargs.pop("history", ()),
            ui_context=self.context,
            analysis_snapshot=self.snapshot,
            api_key="secret",
            result_loader=lambda: copy.deepcopy(self.result),
            **kwargs,
        )

    def test_factual_answer_records_capability_without_using_completion(self) -> None:
        completion = Mock(side_effect=AssertionError("chat completion must not run"))

        result = self.call("住宅はどのように変更しましたか？", completion_with_usage=completion)

        self.assertIn("住宅", result.answer)
        self.assertEqual(result.trace.intent, "factual")
        self.assertEqual(result.trace.capability_names, ("get_simulation_changed_inputs",))
        self.assertTrue(result.trace.fact_ids)
        self.assertIsNone(result.trace.prompt_tokens)
        completion.assert_not_called()

    def test_two_region_comparison_returns_the_existing_unsupported_response(self) -> None:
        result = self.call("水戸市と日立市を比較して")

        self.assertEqual(result.answer_mode, "comparison")
        self.assertIn("地域間比較", result.answer)

    def test_how_to_uses_index_but_not_chat_completion(self) -> None:
        completion = Mock(side_effect=AssertionError("chat completion must not run"))
        embed = Mock(return_value=[1.0])
        search = Mock(return_value=[{
            "text": (
                "## シミュレーション\n"
                "変数を仮に変化させる画面です。\n"
                "- 要因分解グラフでは各変数の寄与を確認できます。\n"
                "- 操作モードは2種類です。\n"
                "- 各要因の影響グラフでは緑が押し上げ、赤が押し下げです。"
            ),
            "source": "manual.md",
        }])

        result = self.call(
            "要因分解の図の見方は？",
            completion_with_usage=completion,
            embed_query=embed,
            search_index=search,
        )

        self.assertEqual(result.trace.intent, "how_to")
        self.assertEqual(result.answer_mode, "manual/how_to")
        self.assertIn("要因分解グラフ", result.answer)
        self.assertIn("緑が押し上げ", result.answer)
        self.assertNotIn("##", result.answer)
        self.assertNotIn("操作モード", result.answer)
        embed.assert_called_once()
        completion.assert_not_called()

    def test_tab_role_question_answers_from_the_section_body(self) -> None:
        embed = Mock(return_value=[1.0])
        search = Mock(return_value=[{
            "text": (
                "各タブの使い方 > (6) シミュレーション\n\n"
                "変数や主成分を仮に変化させたとき、対象の指標がどう変わるかを試算する画面です。\n"
                "上部で「地域」と「指標」を選びます。"
            ),
            "source": "02_各タブの使い方.md",
            "section": "各タブの使い方 > (6) シミュレーション",
        }])

        result = self.call(
            "このタブの役割を教えて",
            embed_query=embed,
            search_index=search,
        )

        self.assertEqual(result.answer_mode, "manual/how_to")
        self.assertIn("試算する画面です", result.answer)
        self.assertNotIn("各タブの使い方 >", result.answer)
        embed.assert_called_once_with("シミュレーションタブ このタブの役割を教えて")

    def test_how_to_matches_question_wording_without_fixed_manual_terms(self) -> None:
        search = Mock(return_value=[{
            "text": (
                "## シミュレーション\n"
                "変更結果の概要を表示します。\n"
                "CSVファイルをアップロードして分析を開始します。\n"
                "設定値を確認します。"
            ),
            "source": "manual.md",
        }])

        result = self.call(
            "アップロードの手順は？",
            embed_query=Mock(return_value=[1.0]),
            search_index=search,
        )

        self.assertIn("アップロード", result.answer)
        self.assertNotIn("変更結果の概要", result.answer)

    def test_next_change_question_returns_grounded_comparison_candidates(self) -> None:
        completion = Mock(return_value=CompletionResult("{}", "gpt-test", 40, 10))
        result = self.call("次に何を変えるべき？", completion_with_usage=completion)

        self.assertEqual(result.trace.intent, "next_candidates")
        self.assertEqual(result.trace.capability_names, ("recommend_simulation_next_inputs",))
        self.assertIn("モデル上で次に比較検討", result.answer)
        self.assertIn("今回変更済み", result.answer)
        self.assertIn("保証しません", result.answer)
        self.assertNotIn("すべき", result.answer)
        self.assertEqual(result.trace.prompt_tokens, 40)
        self.assertEqual(result.trace.completion_tokens, 10)
        self.assertEqual(result.trace.fallback_reason, "invalid_structured_answer")
        completion.assert_called_once()

    def test_next_candidates_are_not_returned_after_the_scenario_changes(self) -> None:
        changed = copy.deepcopy(self.result)
        changed["variable_effects"][0]["change_rate"] = 20.0
        loaded = iter((copy.deepcopy(self.result), changed))
        completion = Mock(return_value=CompletionResult("{}", "gpt-test", 40, 10))

        result = answer(
            question="次に何を変えるべき？",
            history=(),
            ui_context=self.context,
            analysis_snapshot=self.snapshot,
            api_key="secret",
            result_loader=lambda: next(loaded),
            completion_with_usage=completion,
        )

        self.assertEqual(result.trace.fallback_reason, "stale_simulation_result")
        self.assertIn("更新", result.answer)
        self.assertNotIn("所得", result.answer)

    def test_next_candidate_execution_failure_returns_safe_clarification(self) -> None:
        with patch(
            "app.services.chatbot.answer.pipeline.execute_operation_plan",
            side_effect=ValueError("broken handler"),
        ):
            result = self.call("次に何を変えるべき？")

        self.assertEqual(result.answer_mode, "simulation_clarification")
        self.assertIn("候補", result.answer)
        self.assertIn("capability_failed", result.caveats)

    def test_grounded_next_candidate_model_answer_is_used(self) -> None:
        expected_text = (
            "モデル上の比較候補として所得があります。住宅は今回変更済みです。"
            "実施可能性や効果を保証しません。"
        )

        def completion(**kwargs):
            request = json.loads(kwargs["user_prompt"])
            facts = request["facts"]["facts"]
            return CompletionResult(
                json.dumps({
                    "context_version": request["facts"]["context_version"],
                    "claims": [{
                        "text": expected_text,
                        "fact_ids": [facts[0]["fact_id"], facts[1]["fact_id"]],
                    }],
                }, ensure_ascii=False),
                "gpt-test",
                40,
                10,
            )

        result = self.call("次に何を変えるべき？", completion_with_usage=completion)

        self.assertEqual(result.answer, expected_text)
        self.assertIsNone(result.trace.fallback_reason)
        self.assertEqual(len(result.trace.fact_ids), 2)

    def test_followup_inherits_only_a_server_authored_subject(self) -> None:
        result = self.call(
            "その予測寄与は？",
            history=(ChatTurn("assistant", "〈住宅〉について、変更量は10%です。"),),
        )

        self.assertTrue(result.answer.startswith("〈住宅〉について、"))
        self.assertIn("0.2%ポイント", result.answer)
        self.assertNotIn("PC1", result.answer)

    def test_observer_failure_does_not_break_the_answer(self) -> None:
        result = self.call("住宅はどのように変更しましたか？", observer=RaisingObserver())

        self.assertIn("住宅", result.answer)

    def test_observer_wraps_answer_work_and_receives_final_trace_attributes(self) -> None:
        observer = RecordingObserver()

        def load_result():
            self.assertTrue(observer.running)
            return copy.deepcopy(self.result)

        result = answer(
            question="住宅はどのように変更しましたか？",
            history=(),
            ui_context=self.context,
            analysis_snapshot=self.snapshot,
            api_key="secret",
            result_loader=load_result,
            observer=observer,
        )

        self.assertIn("住宅", result.answer)
        self.assertEqual(observer.attributes["intent"], "factual")
        self.assertEqual(
            observer.attributes["capability_names"],
            ("get_simulation_changed_inputs",),
        )

    def test_scope_only_executes_clarification_capability(self) -> None:
        result = self.call("シミュレーションについて質問したい")

        self.assertEqual(result.trace.intent, "clarification")
        self.assertEqual(
            result.trace.capability_names, ("request_simulation_clarification",)
        )

    def test_scope_mismatch_is_traced_as_clarification_without_capability(self) -> None:
        result = self.call("日立市の変更後予測値を教えて")

        self.assertEqual(result.trace.intent, "clarification")
        self.assertEqual(result.trace.capability_names, ())
        self.assertIn("地域", result.answer)

    def test_invalid_interpretive_output_records_the_fallback_and_usage(self) -> None:
        completion = Mock(return_value=CompletionResult("{}", "gpt-test", 80, 5))

        result = self.call(
            "この試算結果をどう解釈すればよいですか？",
            completion_with_usage=completion,
        )

        self.assertEqual(result.trace.intent, "interpretive")
        self.assertEqual(result.trace.fallback_reason, "invalid_structured_answer")
        self.assertEqual(result.trace.prompt_tokens, 80)
        self.assertIn("変更前", result.answer)

    def test_interpretive_question_about_one_change_excludes_other_results(self) -> None:
        completion = Mock(return_value=CompletionResult("{}", "gpt-test", 30, 5))

        result = self.call(
            "住宅の変更について説明して",
            completion_with_usage=completion,
        )

        self.assertEqual(result.trace.intent, "interpretive")
        self.assertIn("住宅", result.answer)
        self.assertNotIn("PC1", result.answer)
        self.assertNotIn("総変化量", result.answer)
        self.assertNotIn("実測値", result.answer)

    def test_natural_reason_question_uses_goal_planner_instead_of_repeating_template(self) -> None:
        self.result["variable_effects"][0]["name"] = "若年女性割合(%)"

        def completion(**kwargs):
            if kwargs["prompt"].name == "chatbot.goal_planner.v1":
                text = json.dumps({
                    "strategy": "interpretive",
                    "subject_ids": ["feature:若年女性割合(%)"],
                    "evidence_roles": ["changed_inputs", "prediction_delta"],
                }, ensure_ascii=False)
                return CompletionResult(text, "gpt-test", 35, 12)
            return CompletionResult("{}", "gpt-test", 50, 5)

        result = self.call(
            "若年女性割合がこんなにきいているのはなぜ？",
            history=(
                ChatTurn("user", "若年女性割合を10%変更した"),
                ChatTurn("assistant", "試算結果を表示しました。"),
            ),
            completion_with_usage=completion,
        )

        self.assertEqual(result.trace.intent, "interpretive")
        self.assertEqual(result.trace.capability_names, (
            "get_simulation_changed_inputs",
            "get_simulation_prediction_delta",
        ))
        self.assertIn("若年女性割合(%)", result.answer)
        self.assertNotIn("どの内容", result.answer)
        self.assertEqual(result.trace.model, "gpt-test")

    def test_interpretive_model_sees_display_values_not_stored_precision(self) -> None:
        self.result["baseline"] = {"predicted": 0.0, "actual": 0.0}
        self.result["variable_effects"][0]["target_delta"] = 1.23456789
        self.result["pc_effects"][0]["target_delta"] = 0.0
        self.result["delta"] = 1.23456789
        self.result["after"] = 1.23456789

        def completion(**kwargs):
            self.assertNotIn("1.23456789", kwargs["user_prompt"])
            self.assertIn("1.235", kwargs["user_prompt"])
            return CompletionResult("{}", "gpt-test", 80, 5)

        result = self.call(
            "この試算結果をどう解釈すればよいですか？",
            completion_with_usage=completion,
        )

        self.assertNotIn("1.23456789", result.answer)
        self.assertIn("1.235", result.answer)

    def test_summary_runs_generator_once_with_one_loaded_result_and_trace(self) -> None:
        self.context = UiContext("summary", "水戸市", "人口増減率")
        loader = Mock(return_value=copy.deepcopy(self.result))
        response = {
            "answer": "現状把握：確認できます。", "answer_mode": "summary_structured",
            "sources": [], "citations": [], "caveats": [], "suggested_questions": [],
            "context_version": "v1", "omitted_claim_count": 0,
        }

        def generate(**kwargs):
            self.assertIs(kwargs["snapshot"], self.snapshot)
            self.assertEqual(kwargs["simulation_result"], self.result)
            kwargs["diagnostics"].update({
                "planner_strategy": "fast_path",
                "capability_names": ("get_summary_analysis_status",),
                "fact_ids": ("capability:summary-test",),
            })
            return response

        observer = RecordingObserver()
        with patch("app.services.chatbot.answer.pipeline.generate_summary_structured_answer",
                   side_effect=generate) as generator:
            result = answer(question="未確認の分析は？", history=(), ui_context=self.context,
                            analysis_snapshot=self.snapshot, api_key="secret", result_loader=loader,
                            observer=observer)
        loader.assert_called_once_with()
        generator.assert_called_once()
        self.assertEqual(result.trace.planner_strategy, "fast_path")
        self.assertEqual(result.trace.capability_names, ("get_summary_analysis_status",))
        self.assertEqual(result.trace.fact_ids, ("capability:summary-test",))
        self.assertEqual(observer.attributes["fact_ids"], result.trace.fact_ids)
        self.assertNotIn("secret", str(observer.attributes))
        self.assertNotIn("trace", result.to_response())

    def test_summary_clarification_and_observer_failure_preserve_answer(self) -> None:
        self.context = UiContext("summary", "水戸市", "人口増減率")
        response = {
            "answer": "現状把握画面で地域を選択してください。",
            "answer_mode": "summary_clarification", "caveats": ["missing_region"],
        }
        with patch("app.services.chatbot.answer.pipeline.generate_summary_structured_answer",
                   return_value=response):
            result = answer(question="結果は？", history=(), ui_context=self.context,
                            analysis_snapshot=self.snapshot, api_key="secret",
                            result_loader=lambda: None, observer=RaisingObserver())
        self.assertEqual(result.trace.intent, "clarification")
        self.assertEqual(result.answer, response["answer"])

    def test_summary_missing_data_uses_real_orchestrator_without_llm(self) -> None:
        completion = Mock(side_effect=AssertionError("LLM must not run"))
        result = answer(question="分析結果は？", history=(),
                        ui_context=UiContext("summary", "水戸市", "人口増減率"),
                        analysis_snapshot=AnalysisSnapshot(None, None, None, None, {}, None),
                        api_key="secret", result_loader=lambda: None,
                        completion_with_usage=completion, observer=RaisingObserver())
        self.assertEqual(result.answer_mode, "summary_clarification")
        self.assertEqual(result.trace.fallback_reason, "missing_data")
        completion.assert_not_called()

    def test_cross_screen_answer_has_japanese_header_and_private_trace(self) -> None:
        snapshot = _summary_snapshot()
        completion = _answer_completion()
        observer = RecordingObserver()

        def with_usage(**kwargs):
            return CompletionResult(completion(**kwargs), "gpt-test", 20, 10)

        result = answer(
            question="どの分析が終わっていますか？", history=(),
            ui_context=UiContext("summary", "水戸市", "人口増減率"),
            analysis_snapshot=snapshot, api_key="secret", result_loader=lambda: None,
            completion_with_usage=with_usage,
            current_version=lambda: context_version_for_snapshot(snapshot),
            cross_screen_from="twodmap", referenced_screens=("impact",), observer=observer,
        )
        self.assertEqual(result.answer_mode, "cross_screen_structured")
        self.assertTrue(result.answer.startswith("（4象限分析タブから、重回帰分析の結果とあわせて回答します）\n"))
        self.assertEqual(result.trace.cross_screen_from, "twodmap")
        self.assertEqual(result.trace.referenced_screens, ("impact",))
        self.assertEqual(observer.attributes["cross_screen_from"], "twodmap")
        self.assertEqual(observer.attributes["referenced_screens"], ("impact",))
        self.assertNotIn("cross_screen_from", result.to_response())
        self.assertNotIn("secret", str(observer.attributes))

    def test_cross_screen_clarification_has_no_result_header(self) -> None:
        result = answer(
            question="結果は？", history=(),
            ui_context=UiContext("summary", "水戸市", "人口増減率"),
            analysis_snapshot=AnalysisSnapshot(None, None, None, None, {}, None),
            api_key="secret", result_loader=lambda: None,
            cross_screen_from="twodmap", referenced_screens=("impact",),
        )
        self.assertEqual(result.answer_mode, "summary_clarification")
        self.assertNotIn("あわせて回答します", result.answer)
        self.assertEqual(result.trace.cross_screen_from, "twodmap")


if __name__ == "__main__":
    unittest.main()
