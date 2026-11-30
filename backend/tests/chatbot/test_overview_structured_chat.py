from __future__ import annotations

import json
import unittest
from collections.abc import Callable
from unittest.mock import Mock

import pandas as pd

from app.services.chatbot.answer import ChatTurn, UiContext, answer
from app.services.chatbot.context import AnalysisSnapshot, context_version_for_snapshot
from app.services.chatbot.overview_structured_chat import OVERVIEW_ANSWER_PROMPT
from app.services.chatbot.structured_answer import STALE_CONTEXT_FALLBACK
from app.services.chatbot.workflow_observer import (
    NOOP_WORKFLOW_OBSERVER,
    answer_workflow_observer_from_environment,
)
from app.services.llm.client import CompletionResult
from evals.chatbot.run_overview_evaluation import FIXED_OVERVIEW_SHEET_NAMES, fixed_overview_dataframe


ClaimWriter = Callable[[list[dict[str, object]]], list[dict[str, object]]]


class RaisingObserver:
    def observe(self, *args, **kwargs):
        raise RuntimeError("telemetry unavailable")


class RecordingObserver:
    def __init__(self) -> None:
        self.attributes = None

    def observe(self, *args, **kwargs):
        result = kwargs["operation"]()
        self.attributes = dict(kwargs["attributes"])
        return result


class ScriptedCompletion:
    """Answer the goal planner and the structured answer call like a model would."""

    def __init__(self, goal: dict[str, object] | None = None, *,
                 write_claims: ClaimWriter | None = None, raw_answer: str | None = None) -> None:
        self.goal = goal
        self.write_claims = write_claims
        self.raw_answer = raw_answer
        self.requests: list[dict[str, object]] = []

    def __call__(self, **kwargs: object) -> CompletionResult:
        self.requests.append(kwargs)
        request = json.loads(str(kwargs["user_prompt"]))
        if "allow_list" in request:
            if self.goal is None:
                raise AssertionError("goal planner must not be called")
            return CompletionResult(json.dumps(self.goal, ensure_ascii=False), "gpt-test", 30, 10)
        if self.raw_answer is not None:
            return CompletionResult(self.raw_answer, "gpt-test", 50, 20)
        if self.write_claims is None:
            raise AssertionError("structured answer must not be called")
        fact_pack = request["facts"]
        draft = {"context_version": fact_pack["context_version"], "claims": self.write_claims(fact_pack["facts"])}
        return CompletionResult(json.dumps(draft, ensure_ascii=False), "gpt-test", 50, 20)


def _no_model_call() -> Mock:
    return Mock(side_effect=AssertionError("this path must not call a model"))


def _first_fact_id(facts: list[dict[str, object]], capability_name: str) -> str:
    return next(str(fact["fact_id"]) for fact in facts if fact["capability_name"] == capability_name)


def _population_change_fact_id(facts: list[dict[str, object]]) -> str:
    return next(
        str(fact["fact_id"]) for fact in facts
        if isinstance(fact["values"], dict) and fact["values"].get("metric") == "人口増減率"
    )


def _ask(question: str, *, compare_region: str | None = None, region: str | None = "水戸市",
         history: tuple[ChatTurn, ...] = (), completion=None, dataframe: pd.DataFrame | None = None,
         use_no_data: bool = False, current_version: Callable[[], str] | None = None, observer=None):
    snapshot = AnalysisSnapshot(
        None if use_no_data else (fixed_overview_dataframe() if dataframe is None else dataframe),
        None, None, None, {}, None,
    )
    version = context_version_for_snapshot(snapshot)
    return answer(
        question=question,
        history=history,
        ui_context=UiContext("overview", region, None, compare_region),
        analysis_snapshot=snapshot,
        api_key="secret",
        completion_with_usage=completion or _no_model_call(),
        current_version=current_version or (lambda: version),
        sheet_names_loader=lambda: FIXED_OVERVIEW_SHEET_NAMES,
        observer=observer,
    )


class OverviewAcceptanceQuestionTest(unittest.TestCase):
    def test_open_questions_return_structured_answers_instead_of_fixed_text(self) -> None:
        cases = (
            ("この地域の特徴は？", None, {"strategy": "interpretive", "subject_ids": ["scope:all"],
                                       "evidence_roles": ["metric_values"]}),
            ("人口増減率が低いのはなぜ？", None, {"strategy": "interpretive", "subject_ids": ["metric:人口増減率"],
                                            "evidence_roles": ["metric_values"]}),
            ("比較地域と何が違う？", "日立市", {"strategy": "interpretive", "subject_ids": ["scope:all"],
                                          "evidence_roles": ["compare_diff"]}),
            ("次に何を見ればいい？", None, {"strategy": "next_candidates", "subject_ids": [],
                                         "evidence_roles": []}),
        )

        for question, compare_region, goal in cases:
            with self.subTest(question=question):
                completion = ScriptedCompletion(goal, write_claims=lambda facts: [
                    {"text": "水戸市の人口増減率は-0.44%です。", "fact_ids": [_population_change_fact_id(facts)]}
                ])

                result = _ask(question, compare_region=compare_region, completion=Mock(side_effect=completion))

                self.assertEqual(result.answer_mode, "overview_structured")
                self.assertNotIn("まだ対応していません", result.answer)
                self.assertNotIn("stale_context", result.caveats)

    def test_follow_up_why_question_answers_about_the_previous_metric(self) -> None:
        first = _ask("人口増減率の偏差値は？")
        completion = ScriptedCompletion(
            {"strategy": "interpretive", "subject_ids": ["metric:人口増減率"], "evidence_roles": ["metric_values"]},
            write_claims=lambda facts: [
                {"text": "水戸市の人口増減率は-0.44%です。", "fact_ids": [_population_change_fact_id(facts)]}
            ],
        )

        result = _ask("それはなぜ？", history=(ChatTurn("user", "人口増減率の偏差値は？"),
                                         ChatTurn("assistant", first.answer)),
                      completion=Mock(side_effect=completion))

        self.assertEqual(result.answer_mode, "overview_structured")
        self.assertTrue(result.answer.startswith("〈人口増減率〉について、"))

    def test_follow_up_ignores_subjects_missing_from_the_current_catalog(self) -> None:
        completion = ScriptedCompletion({"strategy": "clarification", "subject_ids": [], "evidence_roles": []})

        _ask("それはなぜ？", history=(ChatTurn("assistant", "〈地価〉について、上昇しています。"),),
             completion=Mock(side_effect=completion))

        planner_question = json.loads(str(completion.requests[0]["user_prompt"]))["question"]
        self.assertFalse(planner_question.startswith("地価"))

    def test_next_question_uses_one_planning_call_and_a_deterministic_answer(self) -> None:
        completion = Mock(side_effect=ScriptedCompletion(
            {"strategy": "next_candidates", "subject_ids": [], "evidence_roles": []}
        ))

        result = _ask("次に何を見ればいい？", completion=completion)

        self.assertEqual(completion.call_count, 1)
        self.assertIn("次は主成分分析タブを確認できます", result.answer)
        self.assertIn("死亡率の偏差値が46.6", result.answer)
        self.assertEqual(result.trace.intent, "next_candidates")
        self.assertEqual(result.trace.planner_strategy, "next_candidates")
        self.assertEqual(result.trace.evidence_roles, ("next_analysis",))


class OverviewDisplayAndGroundingTest(unittest.TestCase):
    def test_rates_deviation_scores_and_ranks_use_screen_precision(self) -> None:
        metric = _ask("人口増減率の偏差値は？")
        comparison = _ask("人口増減率を比較地域と比較して", compare_region="日立市")

        self.assertIn("-0.44%", metric.answer)
        self.assertIn("偏差値50.3", metric.answer)
        self.assertIn("4地域中2位", metric.answer)
        self.assertIn("日立市-1.53%", comparison.answer)

    def test_claim_naming_the_compare_region_is_kept(self) -> None:
        completion = ScriptedCompletion(
            {"strategy": "interpretive", "subject_ids": ["metric:人口増減率"], "evidence_roles": ["compare_diff"]},
            write_claims=lambda facts: [{
                "text": "水戸市の人口増減率は-0.44%、日立市は-1.53%です。",
                "fact_ids": [_first_fact_id(facts, "get_overview_compare_diff")],
            }],
        )

        result = _ask("人口増減率が比較地域と違うのはなぜ？", compare_region="日立市",
                      completion=Mock(side_effect=completion))

        self.assertEqual(result.omitted_claim_count, 0)
        self.assertIsNone(result.trace.fallback_reason)
        self.assertIn("日立市は-1.53%", result.answer)

    def test_claim_joining_two_regions_falls_back_to_the_comparison_text(self) -> None:
        completion = ScriptedCompletion(
            {"strategy": "interpretive", "subject_ids": ["metric:人口増減率"], "evidence_roles": ["compare_diff"]},
            write_claims=lambda facts: [{
                "text": "水戸市と日立市の人口増減率の差は+1.09%です。",
                "fact_ids": [_first_fact_id(facts, "get_overview_compare_diff")],
            }],
        )

        result = _ask("人口増減率が比較地域と違うのはなぜ？", compare_region="日立市",
                      completion=Mock(side_effect=completion))

        self.assertEqual(result.trace.fallback_reason, "all_claims_rejected")
        self.assertIn("omitted_ungrounded_claims", result.caveats)
        self.assertIn("日立市-1.53%", result.answer)

    def test_panel_questions_skip_the_second_model_call(self) -> None:
        completion = Mock(side_effect=ScriptedCompletion(
            {"strategy": "interpretive", "subject_ids": [], "evidence_roles": ["available_analyses"]}
        ))

        result = _ask("人口ピラミッドの形は？", completion=completion)

        self.assertEqual(completion.call_count, 1)
        self.assertIn("人口ピラミッド - 水戸市", result.answer)

    def test_causal_claim_is_rejected_and_reported(self) -> None:
        completion = ScriptedCompletion(
            {"strategy": "interpretive", "subject_ids": ["metric:人口増減率"], "evidence_roles": ["metric_values"]},
            write_claims=lambda facts: [
                {"text": "水戸市の人口増減率は-0.44%です。", "fact_ids": [_population_change_fact_id(facts)]},
                {"text": "転出率が原因です。", "fact_ids": [_population_change_fact_id(facts)]},
            ],
        )

        result = _ask("人口増減率が低いのはなぜ？", completion=Mock(side_effect=completion))

        self.assertNotIn("原因です", result.answer)
        self.assertIn("omitted_ungrounded_claims", result.caveats)

    def test_all_invalid_metrics_ask_to_check_the_data(self) -> None:
        dataframe = fixed_overview_dataframe()
        dataframe["人口"] = 0

        result = _ask("指標を一覧で見せて", dataframe=dataframe)

        self.assertEqual(result.answer_mode, "overview_clarification")
        self.assertEqual(result.caveats, ("non_finite_value",))


class OverviewPreconditionTest(unittest.TestCase):
    def test_missing_preconditions_return_clarifications_without_model_calls(self) -> None:
        cases = (
            ("人口増減率の値は？", {"use_no_data": True}, "missing_data"),
            ("人口増減率の値は？", {"region": None}, "missing_region"),
            ("比較地域と何が違う？", {}, "missing_compare_region"),
            ("比較地域と何が違う？", {"compare_region": "存在しない市"}, "missing_compare_region"),
        )

        for question, options, code in cases:
            with self.subTest(code=code, options=options):
                completion = _no_model_call()

                result = _ask(question, completion=completion, **options)

                completion.assert_not_called()
                self.assertEqual(result.answer_mode, "overview_clarification")
                self.assertEqual(result.caveats, (code,))

    def test_changed_context_returns_the_stale_fallback(self) -> None:
        result = _ask("人口増減率の偏差値は？", current_version=lambda: "changed-version")

        self.assertEqual(result.answer, STALE_CONTEXT_FALLBACK)
        self.assertEqual(result.caveats, ("stale_context",))

    def test_terminology_questions_use_general_knowledge_without_citations(self) -> None:
        for question in ("偏差値とは？", "偏差値について教えて"):
            with self.subTest(question=question):
                result = _ask(question)

                self.assertEqual(result.answer_mode, "general_knowledge")
                self.assertEqual(result.citations, ())

        for question in ("人口増減率の偏差値38はなぜ低い？", "人口増減率の偏差値について教えて", "社会増減率の値は？"):
            with self.subTest(question=question):
                completion = ScriptedCompletion({"strategy": "clarification", "subject_ids": [], "evidence_roles": []})

                result = _ask(question, completion=Mock(side_effect=completion))

                self.assertNotEqual(result.answer_mode, "general_knowledge")


    def test_metric_definition_questions_explain_the_rate_without_model_calls(self) -> None:
        cases = (
            ("社会増減率とは何？", "『社会増減数』列を同じ地域の『人口』列で割った比率"),
            ("出生率って何？", "合計特殊出生率とは異なります"),
            ("人口増減率の意味は？", "『人口増減数』列"),
        )

        for question, expected_text in cases:
            with self.subTest(question=question):
                result = _ask(question)

                self.assertEqual(result.answer_mode, "general_knowledge")
                self.assertIn(expected_text, result.answer)
                self.assertEqual(result.citations, ())

    def test_deviation_score_definition_with_a_metric_name_stays_a_deviation_score_explanation(self) -> None:
        result = _ask("人口増減率の偏差値とは？")

        self.assertEqual(result.answer_mode, "general_knowledge")
        self.assertIn("平均が50", result.answer)


class OverviewTraceAndPrivacyTest(unittest.TestCase):
    def test_fast_path_trace_records_fast_path_and_overview_facts(self) -> None:
        result = _ask("人口増減率の偏差値は？")

        self.assertEqual(result.trace.intent, "factual")
        self.assertEqual(result.trace.planner_strategy, "fast_path")
        self.assertTrue(result.trace.fact_ids)
        self.assertTrue(all(fact_id.startswith("overview:") for fact_id in result.trace.fact_ids))

    def test_goal_trace_records_goal_fields_and_total_tokens(self) -> None:
        observer = RecordingObserver()
        completion = ScriptedCompletion(
            {"strategy": "interpretive", "subject_ids": ["metric:人口増減率"], "evidence_roles": ["metric_values"]},
            write_claims=lambda facts: [
                {"text": "水戸市の人口増減率は-0.44%です。", "fact_ids": [_population_change_fact_id(facts)]}
            ],
        )

        result = _ask("人口増減率が低いのはなぜ？", completion=Mock(side_effect=completion), observer=observer)

        self.assertEqual(result.trace.planner_strategy, "interpretive")
        self.assertEqual(result.trace.subject_ids, ("metric:人口増減率",))
        self.assertEqual(result.trace.evidence_roles, ("metric_values",))
        self.assertEqual(result.trace.prompt_tokens, 80)
        self.assertEqual(observer.attributes["planner_strategy"], "interpretive")
        self.assertNotIn("secret", json.dumps(observer.attributes, ensure_ascii=False, default=str))

    def test_answer_survives_observer_failure_and_default_observer_is_noop(self) -> None:
        self.assertIs(answer_workflow_observer_from_environment({}), NOOP_WORKFLOW_OBSERVER)

        failed_observer = _ask("人口増減率の偏差値は？", observer=RaisingObserver())
        without_observer = _ask("人口増減率の偏差値は？")

        self.assertEqual(failed_observer.answer, without_observer.answer)

    def test_prompts_exclude_api_key_other_regions_and_raw_population(self) -> None:
        completion = ScriptedCompletion(
            {"strategy": "interpretive", "subject_ids": ["scope:all"], "evidence_roles": ["compare_diff"]},
            write_claims=lambda facts: [{
                "text": "水戸市の人口増減率は-0.44%、日立市は-1.53%です。",
                "fact_ids": [_first_fact_id(facts, "get_overview_compare_diff")],
            }],
        )

        _ask("比較地域と何が違う？", compare_region="日立市", completion=Mock(side_effect=completion))

        self.assertEqual(len(completion.requests), 2)
        for request in completion.requests:
            sent_text = str(request["user_prompt"]) + request["prompt"].system_prompt
            for forbidden in ("secret", "つくば市", "土浦市", "270000"):
                with self.subTest(forbidden=forbidden):
                    self.assertNotIn(forbidden, sent_text)
        self.assertIs(completion.requests[1]["prompt"], OVERVIEW_ANSWER_PROMPT)


if __name__ == "__main__":
    unittest.main()
