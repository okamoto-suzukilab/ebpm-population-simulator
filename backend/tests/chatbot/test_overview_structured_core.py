from __future__ import annotations

import json
import unittest
from unittest.mock import Mock

import pandas as pd

from app.services.chatbot.answer.display import format_display_number
from app.services.chatbot.answer.models import ChatTurn, UiContext
from app.services.chatbot.answer.pipeline import answer
from app.services.chatbot.context import AnalysisSnapshot, context_version_for_snapshot
from app.services.chatbot.overview_structured_chat import build_overview_context_version
from app.services.chatbot.planner.capabilities import DEFAULT_CAPABILITY_REGISTRY
from app.services.chatbot.planner.models import PlannerScreen
from app.services.chatbot.planner.overview_capabilities import build_overview_capability_handlers
from app.services.chatbot.planner.overview_question_intent import (
    resolve_overview_answer_intent,
    resolve_overview_scope,
)
from app.services.chatbot.planner.overview_question_planner import plan_overview_question
from app.services.llm.client import CompletionResult


class OverviewStructuredCoreTest(unittest.TestCase):
    def setUp(self) -> None:
        self.dataframe = pd.DataFrame({
            "市町村": ["水戸市", "日立市", "土浦市", "つくば市"],
            "人口": [1000, 1000, 1000, 1000],
            "人口増減数": [-4, -15, -8, -3],
            "出生数": [8, 5, 6, 9],
        })

    def test_nine_overview_capabilities_are_registered(self) -> None:
        self.assertEqual(len(DEFAULT_CAPABILITY_REGISTRY.for_screen(PlannerScreen.OVERVIEW)), 9)

    def test_single_metric_fast_path_does_not_call_completion(self) -> None:
        scope = resolve_overview_scope(self.dataframe, region="水戸市", compare_region=None)
        intent = resolve_overview_answer_intent("人口増減率の偏差値は？", scope=scope)
        completion = Mock(side_effect=AssertionError("fast path must not call a model"))

        result = plan_overview_question(api_key="secret", question="人口増減率の偏差値は？",
            intent=intent, scope=scope, requested_strategy="factual", completion=completion)

        completion.assert_not_called()
        self.assertEqual(result.planner_strategy, "fast_path")
        self.assertEqual(result.capability_names, ("get_overview_region_metric",))

    def test_bound_handlers_return_finite_values_without_mutating_source(self) -> None:
        original = self.dataframe.copy(deep=True)
        handlers = build_overview_capability_handlers(self.dataframe,
            sheet_names=("人口関係データ", "想定される原因"), is_pca_ready=False, is_impact_ready=False)
        records = handlers["get_overview_metric_summary"]({"region": "水戸市"})

        self.assertTrue(records)
        self.assertTrue(all(record["region_count"] == 4 for record in records))
        self.assertTrue(all(record["rank"] is None or isinstance(record["rank"], int) for record in records))
        pd.testing.assert_frame_equal(self.dataframe, original)

    def test_display_roles_match_overview_precision(self) -> None:
        self.assertEqual(format_display_number(-0.4444, role="rate_percent"), "-0.44")
        self.assertEqual(format_display_number(50.3189, role="deviation_score"), "50.3")

    def test_answer_pipeline_returns_a_grounded_fast_path_without_model_calls(self) -> None:
        snapshot = AnalysisSnapshot(self.dataframe.copy(deep=True), None, None, None, {}, None)
        sheets = ("人口関係データ", "想定される原因", "人口ピラミッド", "県外転出状況")
        analysis_version = context_version_for_snapshot(snapshot)

        result = answer(question="人口増減率の偏差値は？", history=(),
            ui_context=UiContext("overview", "水戸市"), analysis_snapshot=snapshot,
            api_key="secret", completion_with_usage=Mock(side_effect=AssertionError("model call")),
            current_version=lambda: analysis_version, sheet_names_loader=lambda: sheets)

        self.assertEqual(result.answer_mode, "overview_structured")
        self.assertIn("人口増減率", result.answer)
        self.assertIn("偏差値", result.answer)
        self.assertEqual(result.trace.planner_strategy, "fast_path")
        self.assertTrue(all(item.startswith("overview:") for item in result.trace.fact_ids))
        self.assertEqual(set(result.to_response()), {
            "answer", "sources", "citations", "caveats", "suggested_questions",
            "answer_mode", "context_version", "omitted_claim_count",
        })
        self.assertEqual(build_overview_context_version(analysis_version, sheets), result.context_version)

    def test_comparison_fast_path_uses_selected_comparison_region(self) -> None:
        snapshot = AnalysisSnapshot(self.dataframe.copy(deep=True), None, None, None, {}, None)
        version = context_version_for_snapshot(snapshot)
        result = answer(question="人口増減率を比較地域と比較して", history=(),
            ui_context=UiContext("overview", "水戸市", compare_region="日立市"),
            analysis_snapshot=snapshot, api_key="secret",
            completion_with_usage=Mock(side_effect=AssertionError("fast path must not call a model")),
            current_version=lambda: version,
            sheet_names_loader=lambda: ("人口関係データ", "想定される原因"))
        self.assertIn("水戸市", result.answer)
        self.assertIn("日立市", result.answer)
        self.assertIn("差", result.answer)
        self.assertEqual(result.trace.capability_names, ("get_overview_compare_diff",))

    def _answer_overview(self, question: str, *, dataframe: pd.DataFrame | None = None,
                         history: tuple[ChatTurn, ...] = (), completion_with_usage: Mock | None = None):
        snapshot = AnalysisSnapshot(
            (self.dataframe if dataframe is None else dataframe).copy(deep=True), None, None, None, {}, None
        )
        version = context_version_for_snapshot(snapshot)
        return answer(question=question, history=history,
            ui_context=UiContext("overview", "水戸市"), analysis_snapshot=snapshot, api_key="secret",
            completion_with_usage=completion_with_usage or Mock(side_effect=AssertionError("model call")),
            current_version=lambda: version,
            sheet_names_loader=lambda: ("人口関係データ", "想定される原因"))

    def test_metric_list_reports_metrics_omitted_for_missing_values(self) -> None:
        dataframe = self.dataframe.astype({"出生数": float})
        dataframe.loc[dataframe["市町村"] == "水戸市", "出生数"] = float("nan")

        result = self._answer_overview("指標を一覧で見せて", dataframe=dataframe)

        self.assertEqual(result.trace.capability_names, ("get_overview_metric_summary",))
        self.assertIn("人口増減率", result.answer)
        self.assertNotIn("出生率", result.answer)
        self.assertIn("omitted_metrics", result.caveats)
        self.assertIn("欠損または有効でない値のため除外した指標：出生率", result.caveats)

    def test_complete_metric_list_has_no_omitted_metric_caveat(self) -> None:
        result = self._answer_overview("指標を一覧で見せて")

        self.assertNotIn("omitted_metrics", result.caveats)

    def test_single_metric_fast_path_marks_the_subject_for_the_next_turn(self) -> None:
        result = self._answer_overview("人口増減率の偏差値は？")

        self.assertTrue(result.answer.startswith("〈人口増減率〉について、水戸市の人口増減率は-0.4%"))

    def test_follow_up_keeps_subject_when_model_answer_is_adopted(self) -> None:
        first = self._answer_overview("人口増減率の偏差値は？")
        planner_questions: list[str] = []

        def complete(**kwargs: object) -> CompletionResult:
            request = json.loads(str(kwargs["user_prompt"]))
            if "allow_list" in request:
                planner_questions.append(request["question"])
                goal = {"strategy": "interpretive", "subject_ids": ["metric:人口増減率"],
                        "evidence_roles": ["metric_values"]}
                return CompletionResult(json.dumps(goal), "gpt-test", 10, 5)
            fact_pack = request["facts"]
            draft = {
                "context_version": fact_pack["context_version"],
                "claims": [{"text": "水戸市の人口増減率は-0.4%です。",
                            "fact_ids": [fact_pack["facts"][0]["fact_id"]]}],
            }
            return CompletionResult(json.dumps(draft, ensure_ascii=False), "gpt-test", 20, 8)

        result = self._answer_overview(
            "それはなぜ？",
            history=(ChatTurn("user", "人口増減率の偏差値は？"), ChatTurn("assistant", first.answer)),
            completion_with_usage=Mock(side_effect=complete),
        )

        self.assertTrue(planner_questions[0].startswith("人口増減率は"))
        self.assertEqual(result.trace.fallback_reason, None)
        self.assertEqual(result.omitted_claim_count, 0)
        self.assertEqual(result.answer, "〈人口増減率〉について、水戸市の人口増減率は-0.4%です。")

    def test_invalid_model_answer_falls_back_with_runtime_caveat_and_subject_marker(self) -> None:
        def complete(**kwargs: object) -> CompletionResult:
            if "allow_list" in json.loads(str(kwargs["user_prompt"])):
                goal = {"strategy": "interpretive", "subject_ids": ["metric:人口増減率"],
                        "evidence_roles": ["metric_values"]}
                return CompletionResult(json.dumps(goal), "gpt-test", 10, 5)
            return CompletionResult("not json", "gpt-test", 20, 8)

        result = self._answer_overview("人口増減率が低いのはなぜ？", completion_with_usage=Mock(side_effect=complete))

        self.assertEqual(result.trace.fallback_reason, "invalid_structured_answer")
        self.assertIn("invalid_structured_answer", result.caveats)
        self.assertTrue(result.answer.startswith("〈人口増減率〉について、"))


if __name__ == "__main__":
    unittest.main()
