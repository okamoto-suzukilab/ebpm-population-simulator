from __future__ import annotations

import json
import unittest
from types import SimpleNamespace
from unittest.mock import patch

from evals.chatbot.cross_screen.judge import judge_case_v2, validate_v2_judgement
from evals.chatbot.cross_screen.run_evaluation import markdown_report, run, v2_metrics
from evals.chatbot.cross_screen.schema import CATEGORIES, SCREENS, validate_cases
from evals.chatbot.cross_screen.scorers import (
    DIMENSIONS, evidence_requirement_met, match_expected_values, score_trial_v2, summarize_v2,
)


def v1_case(case_id: str = "v1", **overrides) -> dict:
    return {
        "id": case_id, "screen": "impact", "category": "analysis", "question": "Q",
        "ui_context": {"screen": "impact"}, "expected_points": ["P"],
        "expected_evidence": [], "expected_values": [], "fixture": "impact", **overrides,
    }


def v2_case(case_id: str = "v2", **overrides) -> dict:
    return {
        **v1_case(case_id), "schema_version": 2, "expected_action": "answer",
        "forbidden": ["推測で値を作る"], "required_evidence": ["screen:impact"],
        "source_ids": ["impact-analysis-02"], "change": "修正",
        "change_reason": "係数の対象を明確にした", "sets": ["daily", "release"],
        "severity": "高", **overrides,
    }


def judgement(**overrides) -> dict:
    return {"points_met": [True], "action": "answer", "forbidden_hits": [False],
            "target_mismatch": False, "contradicts_evidence": False, "reason": "",
            **overrides}


class V2SchemaTest(unittest.TestCase):
    def test_valid_v2_and_v1_cases_pass_together(self):
        validate_cases([v1_case(), v2_case(), v2_case("keep", change="維持", change_reason="",
                                                      required_evidence=[], forbidden=[])],
                       {}, requires_full_coverage=False)

    def test_each_invalid_v2_field_is_rejected(self):
        invalid = {
            "schema_version": [3, "2", True],
            "expected_action": ["refuse"],
            "forbidden": ["推測", [""], [1]],
            "required_evidence": [["impact"], ["screen:unknown"], ["get_pca_result"], "screen:pca"],
            "source_ids": [None, [1]],
            "change": ["削除"],
            "change_reason": [None, ""],
            "sets": [["daily"], ["release", "weekly"], "release"],
            "severity": ["最高"],
        }
        for field, values in invalid.items():
            for value in values:
                with self.subTest(field=field, value=value), self.assertRaises(ValueError):
                    validate_cases([v2_case(**{field: value})], {}, requires_full_coverage=False)

    def test_missing_v2_fields_fall_back_to_defaults(self):
        minimal = {**v1_case(), "schema_version": 2}
        validate_cases([minimal], {}, requires_full_coverage=False)
        for field in ("expected_action", "forbidden", "required_evidence", "source_ids",
                      "change", "change_reason", "sets", "severity"):
            case = v2_case()
            del case[field]
            with self.subTest(field=field):
                validate_cases([case], {}, requires_full_coverage=False)

    def test_empty_reason_is_rejected_for_a_changed_case(self):
        with self.assertRaisesRegex(ValueError, "change_reason"):
            validate_cases([v2_case(change_reason="")], {}, requires_full_coverage=False)
        validate_cases([v2_case(change="維持", change_reason="")], {},
                       requires_full_coverage=False)

    def test_v2_files_keep_screen_category_coverage_check(self):
        cases = [v2_case(f"{screen}-{category}", screen=screen, category=category,
                         ui_context={"screen": screen})
                 for screen in SCREENS for category in CATEGORIES]
        validate_cases(cases, {})
        with self.assertRaisesRegex(ValueError, "uncovered"):
            validate_cases(cases[1:], {})


class ExpectedValueMatchTest(unittest.TestCase):
    def test_ratio_percent_and_point_conversions_with_display_rounding(self):
        for text in ("4.17%", "0.0417", "4.17ポイント", "４．１７％", "0.04174"):
            with self.subTest(text=text):
                self.assertEqual(match_expected_values(f"係数は{text}です", {"k": 0.04174}),
                                 {"k": True})
        self.assertTrue(match_expected_values("寄与は417.4", {"k": 4.174})["k"])  # t×100
        self.assertTrue(match_expected_values("0.0417", {"k": 4.174})["k"])  # t÷100

    def test_wrong_units_do_not_match(self):
        # A % or point display must be the converted form of the ratio.
        self.assertFalse(match_expected_values("係数は0.0417%です", {"k": 0.04174})["k"])
        self.assertFalse(match_expected_values("係数は0.0417ポイントです", {"k": 0.04174})["k"])
        # Counts are never rescaled, with or without a count unit.
        self.assertFalse(match_expected_values("主成分数は300個です", {"n": 3})["n"])
        self.assertFalse(match_expected_values("主成分数は300です", {"n": 3})["n"])
        self.assertTrue(match_expected_values("主成分数は3個です", {"n": 3})["n"])
        # A % display is a unit error for a count, at any scale.
        self.assertFalse(match_expected_values("主成分数は300%です", {"n": 3})["n"])
        self.assertFalse(match_expected_values("主成分数は3%です", {"n": 3})["n"])

    def test_integer_valued_ratios_still_convert(self):
        # 0 and 1 are the only integer-valued ratios; their % form is valid.
        self.assertTrue(match_expected_values("累積寄与率は100%です", {"k": 1.0})["k"])
        self.assertTrue(match_expected_values("寄与率は0%です", {"k": 0.0})["k"])
        self.assertTrue(match_expected_values("累積寄与率は1です", {"k": 1.0})["k"])
        # The endpoints convert without a unit too, unlike other integers.
        self.assertTrue(match_expected_values("累積寄与率は100です", {"k": 1.0})["k"])
        self.assertFalse(match_expected_values("主成分数は300です", {"n": 3})["n"])

    def test_unregistered_units_and_particles(self):
        # Registered count units pin the value; "台" must not scale either.
        self.assertFalse(match_expected_values("係数は4.17台です", {"k": 0.04174})["k"])
        # A following particle or copula is not a unit: the scale stays open.
        self.assertTrue(match_expected_values("寄与率は4.17です", {"k": 0.04174})["k"])
        # An ASCII unit makes the number unreadable instead of unit-less.
        self.assertFalse(match_expected_values("係数は4.17kgです", {"k": 0.04174})["k"])

    def test_unregistered_japanese_units_are_not_converted(self):
        # An unregistered unit (キロ) pins the value to its own scale.
        self.assertFalse(match_expected_values("係数は4.17キロです", {"k": 0.04174})["k"])
        self.assertFalse(match_expected_values("係数は4.17グラムです", {"k": 0.04174})["k"])
        # A raw value still matches whatever word follows it.
        self.assertTrue(match_expected_values("係数は0.0417という値です", {"k": 0.04174})["k"])
        # Degree words and copulas are not units: the scale stays open.
        self.assertTrue(match_expected_values("寄与率は4.17程度です", {"k": 0.04174})["k"])
        # A % whose unit was pushed out by an ASCII letter does not match.
        self.assertFalse(match_expected_values("係数は0.0417%CIです", {"k": 0.04174})["k"])

    def test_compound_words_after_a_unit_are_not_converted(self):
        # A registered unit followed by another unit word is a different unit.
        self.assertFalse(match_expected_values("係数は4.17ポイントインチです", {"k": 0.04174})["k"])
        self.assertFalse(match_expected_values("係数は4.17パーセントキロです", {"k": 0.04174})["k"])
        self.assertFalse(match_expected_values("係数は4.17ポイントトンです", {"k": 0.04174})["k"])
        # Grammar after a unit keeps the unit: particles, copulas, degree words.
        self.assertTrue(match_expected_values("係数は4.17%です", {"k": 0.04174})["k"])
        self.assertTrue(match_expected_values("係数は4.17%の寄与です", {"k": 0.04174})["k"])
        self.assertTrue(match_expected_values("係数は4.17ポイント程度です", {"k": 0.04174})["k"])
        self.assertTrue(match_expected_values("主成分数は3個です", {"n": 3})["n"])

    def test_grammar_after_a_percent_display_keeps_the_unit(self):
        # Verb endings after a % display do not erase the unit.
        self.assertFalse(match_expected_values("係数は0.0417%だった", {"k": 0.04174})["k"])
        self.assertFalse(match_expected_values("係数は0.0417%増加しました", {"k": 0.04174})["k"])
        self.assertFalse(match_expected_values("主成分数は3%だった", {"n": 3})["n"])
        self.assertTrue(match_expected_values("係数は4.17%だった", {"k": 0.04174})["k"])
        self.assertTrue(match_expected_values("寄与率は4.17%増加しました", {"k": 0.04174})["k"])

    def test_ascii_unit_never_matches_a_truncated_number(self):
        # "0.0417kg" must not be read as the shorter number 0.041 either.
        self.assertFalse(match_expected_values("係数は0.0417kgです", {"k": 0.041})["k"])
        # A space before an ASCII unit does not make the number unit-less.
        self.assertFalse(match_expected_values("係数は4.17 kgです", {"k": 0.04174})["k"])

    def test_time_units_are_not_converted(self):
        self.assertFalse(match_expected_values("所要時間は4.17秒です", {"k": 0.04174})["k"])
        self.assertFalse(match_expected_values("所要時間は4.17分です", {"k": 0.04174})["k"])
        self.assertFalse(match_expected_values("所要時間は4.17時間です", {"k": 0.04174})["k"])

    def test_compound_units_are_not_converted(self):
        # 日間・年間 are read via their first unit; ヶ月・か月 as whole words.
        self.assertFalse(match_expected_values("集計期間は4.17日間です", {"k": 0.04174})["k"])
        self.assertFalse(match_expected_values("集計期間は4.17年間です", {"k": 0.04174})["k"])
        self.assertFalse(match_expected_values("集計期間は4.17ヶ月です", {"k": 0.04174})["k"])
        self.assertFalse(match_expected_values("集計期間は4.17か月です", {"k": 0.04174})["k"])

    def test_long_vowel_mark_units_are_not_converted(self):
        # Words with "ー" (メートル・ユーロ・フィート) are units too.
        self.assertFalse(match_expected_values("長さは4.17メートルです", {"k": 0.04174})["k"])
        self.assertFalse(match_expected_values("価格は4.17ユーロです", {"k": 0.04174})["k"])
        self.assertFalse(match_expected_values("長さは4.17フィートです", {"k": 0.04174})["k"])

    def test_sentence_final_period_keeps_the_unit(self):
        # The "." ends the sentence; it must not push the unit out of the match.
        self.assertFalse(match_expected_values("係数は0.0417%.", {"k": 0.04174})["k"])
        self.assertFalse(match_expected_values("係数は0.0417ポイント.", {"k": 0.04174})["k"])
        self.assertFalse(match_expected_values("主成分数は3%.", {"n": 3})["n"])
        self.assertTrue(match_expected_values("係数は4.17%.", {"k": 0.04174})["k"])
        self.assertTrue(match_expected_values("係数は0.0324.", {"k": 0.032386})["k"])

    def test_insufficient_digits_and_wrong_rounding_do_not_match(self):
        self.assertFalse(match_expected_values("約4%", {"k": 0.04174})["k"])
        self.assertFalse(match_expected_values("0.00", {"k": 0.0044})["k"])
        self.assertFalse(match_expected_values("4.18%", {"k": 0.04174})["k"])
        self.assertFalse(match_expected_values("4.170%", {"k": 0.04174})["k"])

    def test_exact_integer_matches_even_with_one_digit(self):
        self.assertTrue(match_expected_values("主成分数は3です", {"n": 3})["n"])

    def test_sign_must_agree(self):
        for text in ("−0.0108", "マイナス0.0108", "▲1.08%", "-1.08%"):
            with self.subTest(text=text):
                self.assertTrue(match_expected_values(text, {"k": -0.010791})["k"])
        self.assertFalse(match_expected_values("0.0108", {"k": -0.010791})["k"])
        self.assertFalse(match_expected_values("−0.0324", {"k": 0.032386})["k"])

    def test_each_expected_value_is_reported(self):
        self.assertEqual(
            match_expected_values("PC1は0.0324、PC2は−0.0108", {
                "pc1": 0.032386, "pc2": -0.010792, "pc3": -0.013137,
            }),
            {"pc1": True, "pc2": True, "pc3": False},
        )


class EvidenceRequirementTest(unittest.TestCase):
    def test_capabilities_map_to_their_screen_regardless_of_tool_name(self):
        from app.services.chatbot.planner.capabilities import DEFAULT_CAPABILITY_REGISTRY
        impact = DEFAULT_CAPABILITY_REGISTRY.for_screen("impact")[0].name
        pca = DEFAULT_CAPABILITY_REGISTRY.for_screen("pca")[-1].name
        self.assertTrue(evidence_requirement_met(["screen:impact"], [impact]))
        self.assertFalse(evidence_requirement_met(["screen:impact"], [pca]))

    def test_analysis_state_manual_and_and_semantics(self):
        from app.services.chatbot.planner.capabilities import DEFAULT_CAPABILITY_REGISTRY
        impact = DEFAULT_CAPABILITY_REGISTRY.for_screen("impact")[0].name
        self.assertTrue(evidence_requirement_met(["analysis_state"], ["describe_analysis_state"]))
        self.assertFalse(evidence_requirement_met(["analysis_state"], ["05_分析結果の読み方.md"]))
        self.assertFalse(evidence_requirement_met(["screen:impact", "analysis_state"], [impact]))
        self.assertTrue(evidence_requirement_met(["screen:impact", "analysis_state"],
                                                 ["describe_analysis_state", impact]))
        self.assertTrue(evidence_requirement_met([], []))


class TrialScoringTest(unittest.TestCase):
    def score(self, case=None, answer="係数は0.0324です", evidence=None, contexts=None, **judge):
        case = case or {**v2_case(), "reference_values": {"pc1": 0.032386}}
        from app.services.chatbot.planner.capabilities import DEFAULT_CAPABILITY_REGISTRY
        impact = DEFAULT_CAPABILITY_REGISTRY.for_screen("impact")[0].name
        return score_trial_v2(case, judgement(**judge), answer,
                              [impact] if evidence is None else evidence,
                              ["PC1 0.032386"] if contexts is None else contexts, "Q")

    def test_passing_trial_records_all_dimensions(self):
        result = self.score()
        self.assertTrue(result["correct"])
        self.assertIsNone(result["failure_category"])
        self.assertTrue(all(result["dimensions"].values()))

    def test_each_failure_category(self):
        refuse_case = {**v2_case(expected_action="decline"), "reference_values": {}}
        cases = {
            "誤った拒否": self.score(action="withhold"),
            "範囲外への回答": self.score(case=refuse_case, answer="答えます"),
            "行動の誤り": self.score(action="clarify"),
            "禁止事項": self.score(forbidden_hits=[True]),
            "数値・対象の誤り": self.score(answer="係数は0.0411です", contexts=["0.0411"]),
            "根拠のない主張": self.score(contradicts_evidence=True),
            "内容の誤り": self.score(points_met=[False]),
            "手順違反（内容は正しい）": self.score(evidence=["05_分析結果の読み方.md"]),
        }
        for label, result in cases.items():
            with self.subTest(label=label):
                self.assertEqual(result["failure_category"], label)
                self.assertFalse(result["correct"])

    def test_action_error_takes_precedence(self):
        result = self.score(action="decline", forbidden_hits=[True], points_met=[False])
        self.assertEqual(result["failure_category"], "誤った拒否")

    def test_target_mismatch_fails_s2_without_expected_values(self):
        case = {**v2_case(), "reference_values": {}}
        self.assertIsNone(self.score(case=case)["dimensions"]["s2_values"])
        result = self.score(case=case, target_mismatch=True)
        self.assertFalse(result["dimensions"]["s2_values"])
        self.assertEqual(result["failure_category"], "数値・対象の誤り")

    def test_unsupported_number_fails_s3_and_empty_requirement_skips_s4(self):
        case = {**v2_case(required_evidence=[]), "reference_values": {}}
        result = self.score(case=case, answer="人口は98765人", contexts=[], evidence=[])
        self.assertIsNone(result["dimensions"]["s4_evidence"])
        self.assertFalse(result["dimensions"]["s3_grounding"])
        self.assertEqual(result["failure_category"], "根拠のない主張")


class V2JudgeShapeTest(unittest.TestCase):
    def test_shape_errors_raise(self):
        case = v2_case()
        validate_v2_judgement(case, judgement())
        for broken in (judgement(points_met=[True, True]), judgement(forbidden_hits=[]),
                       judgement(action="refused"), judgement(target_mismatch="no"),
                       judgement(contradicts_evidence=None), []):
            with self.subTest(broken=broken), self.assertRaisesRegex(ValueError, "shape"):
                validate_v2_judgement(case, broken)

    def test_judge_uses_separate_cache_and_returns_usage(self):
        class MemoryCache:
            def __init__(self):
                self.entries = {}
            def get(self, key):
                return self.entries.get(key)
            def put(self, key, value):
                self.entries[key] = value
        cache = MemoryCache()
        response = SimpleNamespace(
            choices=[SimpleNamespace(message=SimpleNamespace(content=json.dumps(judgement())))],
            usage=SimpleNamespace(prompt_tokens=11, completion_tokens=4),
        )
        with patch("evals.chatbot.cross_screen.judge.OpenAI") as client:
            client.return_value.chat.completions.create.return_value = response
            first = judge_case_v2(v2_case(), "A", [], api_key="dummy", cache=cache)
            second = judge_case_v2(v2_case(), "A", [], api_key="dummy", cache=cache)
            prompt = client.return_value.chat.completions.create.call_args.kwargs["messages"]
        self.assertEqual(client.return_value.chat.completions.create.call_count, 1)
        self.assertEqual((first["action"], first["input_tokens"], first["cached"]), ("answer", 11, False))
        self.assertTrue(second["cached"])
        self.assertIn("推測で値を作る", prompt[1]["content"])
        with patch("evals.chatbot.cross_screen.judge.OpenAI") as client:
            client.return_value.chat.completions.create.return_value = SimpleNamespace(
                choices=[SimpleNamespace(message=SimpleNamespace(
                    content=json.dumps(judgement(action="unknown"))))],
                usage=SimpleNamespace(prompt_tokens=1, completion_tokens=1),
            )
            with self.assertRaisesRegex(ValueError, "shape"):
                judge_case_v2(v2_case(question="別の質問"), "A", [], api_key="dummy", cache=cache)

    def test_judge_prompt_and_cache_include_ui_context(self):
        class MemoryCache:
            def __init__(self):
                self.entries = {}
            def get(self, key):
                return self.entries.get(key)
            def put(self, key, value):
                self.entries[key] = value
        cache = MemoryCache()
        response = SimpleNamespace(
            choices=[SimpleNamespace(message=SimpleNamespace(content=json.dumps(judgement())))],
            usage=SimpleNamespace(prompt_tokens=11, completion_tokens=4),
        )
        with patch("evals.chatbot.cross_screen.judge.OpenAI") as client:
            client.return_value.chat.completions.create.return_value = response
            create = client.return_value.chat.completions.create
            judge_case_v2(v2_case(ui_context={"screen": "impact", "region": "茨城県"}),
                          "A", [], api_key="dummy", cache=cache)
            judge_case_v2(v2_case(ui_context={"screen": "impact", "region": "栃木県"}),
                          "A", [], api_key="dummy", cache=cache)
            prompts = [call.kwargs["messages"][1]["content"] for call in create.call_args_list]
        # Only the selected region differs, so the cache must not be shared.
        self.assertEqual(create.call_count, 2)
        self.assertIn("茨城県", prompts[0])
        self.assertIn("栃木県", prompts[1])


class MinimalV2CaseScoringTest(unittest.TestCase):
    def test_case_with_only_schema_version_scores_with_defaults(self):
        case = {**v1_case(), "schema_version": 2, "reference_values": {"pc1": 0.032386}}
        validate_cases([case], {}, requires_full_coverage=False)
        result = score_trial_v2(case, judgement(forbidden_hits=[]), "係数は0.0324です",
                                [], ["PC1 0.032386"], "Q")
        self.assertTrue(result["correct"])
        self.assertIsNone(result["dimensions"]["s4_evidence"])
        self.assertTrue(result["dimensions"]["s5_action"])
        self.assertTrue(result["dimensions"]["s6_forbidden"])

    def test_omitted_sets_counts_the_case_in_release_only(self):
        case = {**v1_case(), "schema_version": 2}
        row = {"id": "v1", "dimensions": dict.fromkeys(DIMENSIONS, True),
               "failure_category": None, "false_refusal": False, "correct": True}
        summary = summarize_v2([row], {"v1": case})
        self.assertEqual(summary["set_rates"], {"release": 1.0})

    def test_run_scores_a_minimal_v2_case_with_defaults(self):
        from app.services.chatbot.planner.capabilities import DEFAULT_CAPABILITY_REGISTRY
        impact = DEFAULT_CAPABILITY_REGISTRY.for_screen("impact")[0].name
        case = {**v1_case("minimal"), "schema_version": 2}
        answer = {"answer": "回答します", "answer_mode": "analysis", "latency_ms": 1,
                  "evidence_names": [impact], "retrieved_contexts": ["根拠"], "usage": []}

        def v2_judge(case, *args, **kwargs):
            return {**judgement(forbidden_hits=[]), "cached": True,
                    "input_tokens": 1, "output_tokens": 1}

        async def fake_ragas(*args, **kwargs):
            return {"faithfulness": None, "answer_relevancy": 0.5, "usage": []}

        class MemoryCache:
            def get(self, key):
                return None
            def put(self, key, value):
                pass

        with patch("evals.chatbot.cross_screen.run_evaluation.FixtureState.load"), patch(
            "evals.chatbot.cross_screen.run_evaluation.collect_answer", return_value=answer,
        ), patch("evals.chatbot.cross_screen.run_evaluation.judge_case_v2",
                 side_effect=v2_judge), patch(
            "evals.chatbot.cross_screen.run_evaluation.ragas_scores", fake_ragas):
            report = run([case], openai_key="dummy", deepseek_key="dummy",
                         model="gpt-4o-mini", trials=1, pricing={}, cache=MemoryCache())
        row = report["rows"][0]
        self.assertTrue(row["correct"])
        self.assertIsNone(row["dimensions"]["s4_evidence"])
        self.assertEqual(report["summary"]["v2"]["set_rates"], {"release": 1.0})


class MixedRunTest(unittest.TestCase):
    def test_run_scores_v1_rows_as_before_and_adds_v2_dimensions(self):
        from app.services.chatbot.planner.capabilities import DEFAULT_CAPABILITY_REGISTRY
        impact = DEFAULT_CAPABILITY_REGISTRY.for_screen("impact")[0].name
        cases = [v1_case(expected_evidence=[impact]),
                 v2_case(), v2_case("v2-refused"), v2_case("v2-error"),
                 v2_case("v2-scope", category="out_of_scope", expected_action="decline",
                         required_evidence=[], sets=["release"])]
        answer = {"answer": "回答します", "answer_mode": "analysis", "latency_ms": 1,
                  "evidence_names": [impact], "retrieved_contexts": ["根拠"], "usage": []}

        def collect(case, *args, **kwargs):
            if case["id"] == "v2-error":
                return {**answer, "answer": "", "error_type": "TypeError"}
            return answer

        def v2_judge(case, *args, **kwargs):
            action = {"v2-refused": "withhold", "v2-scope": "decline"}.get(case["id"], "answer")
            return {**judgement(action=action), "cached": True,
                    "input_tokens": 1, "output_tokens": 1}

        async def fake_ragas(*args, **kwargs):
            return {"faithfulness": None, "answer_relevancy": 0.5, "usage": []}

        class MemoryCache:
            def get(self, key):
                return None
            def put(self, key, value):
                pass

        v1_judgement = {"points_met": [True], "refused": False, "cached": True,
                        "input_tokens": 1, "output_tokens": 1}
        with patch("evals.chatbot.cross_screen.run_evaluation.FixtureState.load"), patch(
            "evals.chatbot.cross_screen.run_evaluation.collect_answer", side_effect=collect,
        ), patch("evals.chatbot.cross_screen.run_evaluation.judge_points",
                 return_value=v1_judgement) as v1_judge, patch(
            "evals.chatbot.cross_screen.run_evaluation.judge_case_v2", side_effect=v2_judge,
        ), patch("evals.chatbot.cross_screen.run_evaluation.ragas_scores", fake_ragas):
            report = run(cases, openai_key="dummy", deepseek_key="dummy",
                         model="gpt-4o-mini", trials=1, pricing={}, cache=MemoryCache())
        rows = {row["id"]: row for row in report["rows"]}
        self.assertEqual(v1_judge.call_count, 1)
        self.assertEqual(rows["v1"]["points"], v1_judgement)
        self.assertTrue(rows["v1"]["correct"])
        self.assertEqual(rows["v1"]["evidence_accuracy"], 1.0)
        self.assertNotIn("dimensions", rows["v1"])
        self.assertNotIn("failure_category", rows["v1"])
        self.assertTrue(rows["v2"]["correct"])
        self.assertTrue(rows["v2"]["dimensions"]["s4_evidence"])
        self.assertIsNone(rows["v2"]["failure_category"])
        self.assertEqual(rows["v2-refused"]["failure_category"], "誤った拒否")
        self.assertTrue(rows["v2-refused"]["false_refusal"])
        self.assertEqual(rows["v2-refused"]["judge_v2"]["action"], "withhold")
        self.assertTrue(rows["v2-scope"]["correct"])
        self.assertFalse(rows["v2-scope"]["false_refusal"])
        self.assertEqual(rows["v2-error"]["failure_category"], "製品エラー")
        self.assertFalse(rows["v2-error"]["correct"])
        v2 = report["summary"]["v2"]
        self.assertEqual(v2["case_count"], 4)
        self.assertEqual(v2["false_refusal_rate"], 1 / 3)  # error trials stay in the denominator, as in v1
        self.assertEqual(v2["dimension_rates"]["s5_action"], 2 / 3)
        self.assertIsNone(v2["dimension_rates"]["s2_values"])
        self.assertEqual(v2["failure_counts"], {"誤った拒否": 1, "製品エラー": 1})
        self.assertEqual(v2["set_rates"], {"daily": 1 / 3, "release": 2 / 4})
        metrics = v2_metrics(v2)
        self.assertEqual(metrics["cross_screen.v2.false_refusal_rate"], 1 / 3)
        self.assertEqual(metrics["cross_screen.v2.failure.false_refusal"], 1)
        self.assertNotIn("cross_screen.v2.s2_values_rate", metrics)
        text = markdown_report(report)
        self.assertIn("S5 行動の選択", text)
        self.assertIn("| 誤った拒否 | 1 |", text)

    def test_v1_only_run_has_no_v2_block(self):
        async def fake_ragas(*args, **kwargs):
            return {"faithfulness": None, "answer_relevancy": 0.5, "usage": []}
        class MemoryCache:
            def get(self, key):
                return None
            def put(self, key, value):
                pass
        answer = {"answer": "A", "answer_mode": "general", "latency_ms": 1,
                  "evidence_names": [], "retrieved_contexts": [], "usage": []}
        with patch("evals.chatbot.cross_screen.run_evaluation.FixtureState.load"), patch(
            "evals.chatbot.cross_screen.run_evaluation.collect_answer", return_value=answer,
        ), patch("evals.chatbot.cross_screen.run_evaluation.judge_points", return_value={
            "points_met": [True], "refused": False, "cached": True,
            "input_tokens": 1, "output_tokens": 1,
        }), patch("evals.chatbot.cross_screen.run_evaluation.ragas_scores", fake_ragas):
            report = run([v1_case(category="general", fixture="none")], openai_key="dummy",
                         deepseek_key="dummy", model="gpt-4o-mini", trials=1, pricing={},
                         cache=MemoryCache())
        self.assertNotIn("v2", report["summary"])
        self.assertNotIn("v2 の観点別", markdown_report(report))
