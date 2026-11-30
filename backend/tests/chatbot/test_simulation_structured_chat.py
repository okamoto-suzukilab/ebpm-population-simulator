from __future__ import annotations

import copy
import json
import unittest
from unittest.mock import Mock

from app.services.chatbot.context import AnalysisSnapshot, context_version_for_snapshot
from app.services.chatbot.simulation_structured_chat import (
    generate_simulation_structured_answer,
)
from app.services.chatbot.simulation_fact_answer import format_change_number
from backend.tests.chatbot.test_simulation_capabilities import simulation_result


def _snapshot() -> AnalysisSnapshot:
    return AnalysisSnapshot(
        dataframe=None,
        cause_dataframe=None,
        pca_result={"columns": ["住宅"], "scores": [[0.0], [1.0]]},
        pca_components_count=1,
        pca_labels={"PC1": "住環境"},
        impact_result={"n_components": 1, "targets": {}, "derived_contributions": {}},
    )


def _current_result(snapshot: AnalysisSnapshot) -> dict:
    result = simulation_result()
    result["context_version"] = context_version_for_snapshot(snapshot)
    return result


def _answer_first_fact(text: str):
    def completion(**kwargs):
        request = json.loads(kwargs["user_prompt"])
        fact = request["facts"]["facts"][0]
        return json.dumps({
            "context_version": request["facts"]["context_version"],
            "claims": [{"text": text, "fact_ids": [fact["fact_id"]]}],
            "suggested_questions": ["何を変更した試算ですか？"],
        }, ensure_ascii=False)
    return completion


class SimulationStructuredChatTest(unittest.TestCase):
    def test_fact_number_formatter_uses_the_prediction_display_contract(self) -> None:
        self.assertEqual(format_change_number(1.23456789), "1.235")
        self.assertEqual(format_change_number(1e-7), "0.001未満")
        self.assertEqual(format_change_number(-0.0, with_sign=True), "0")
        self.assertEqual(format_change_number(0.3, with_sign=True), "+0.3")

    def test_general_knowledge_does_not_require_result_or_llm(self) -> None:
        completion = Mock(side_effect=AssertionError("LLM must not run"))
        snapshotter = Mock(side_effect=AssertionError("snapshot must not be read"))

        result = generate_simulation_structured_answer(
            api_key="secret",
            message="シミュレーションとは何ですか？",
            completion=completion,
            snapshotter=snapshotter,
        )

        self.assertEqual(result["answer_mode"], "simulation_general_guidance")
        self.assertIn("what-if", result["answer"])
        self.assertIn("保証", result["answer"])
        completion.assert_not_called()
        snapshotter.assert_not_called()

    def test_result_guarantee_question_is_answered_as_general_caution(self) -> None:
        result = generate_simulation_structured_answer(
            api_key="secret",
            message="シミュレーション結果どおりの人口になりますか？",
            completion=Mock(side_effect=AssertionError("LLM must not run")),
            snapshotter=Mock(side_effect=AssertionError("snapshot must not be read")),
        )

        self.assertEqual(result["answer_mode"], "simulation_general_guidance")
        self.assertIn("保証", result["answer"])

    def test_before_after_answer_distinguishes_prediction_from_actual(self) -> None:
        snapshot = _snapshot()
        stored = _current_result(snapshot)
        result = generate_simulation_structured_answer(
            api_key="secret",
            message="変更前と変更後の予測値を教えて",
            current_region="水戸市",
            current_target="人口増減率",
            completion=_answer_first_fact(
                "変更前の予測値は-0.5%ポイント、変更後の試算値は-0.2%ポイントで、"
                "予測変化量は0.3%ポイントです。"
            ),
            snapshotter=lambda: snapshot,
            current_version=lambda: context_version_for_snapshot(snapshot),
            result_loader=lambda: copy.deepcopy(stored),
        )

        self.assertEqual(result["answer_mode"], "simulation_structured")
        self.assertEqual(result["omitted_claim_count"], 0)
        self.assertIn("変更前後", result["citations"][0]["label"])
        self.assertTrue(result["citations"][0]["id"].startswith("simulation:"))
        self.assertTrue(any("保証しない" in item for item in result["caveats"]))

    def test_actual_comparison_does_not_include_after_value_or_call_model(self) -> None:
        snapshot = _snapshot()
        stored = _current_result(snapshot)
        completion = Mock(side_effect=AssertionError("LLM must not run"))

        result = generate_simulation_structured_answer(
            api_key="secret",
            message="変更前の予測値と実測値を比較して",
            current_region="水戸市",
            current_target="人口増減率",
            completion=completion,
            snapshotter=lambda: snapshot,
            current_version=lambda: context_version_for_snapshot(snapshot),
            result_loader=lambda: copy.deepcopy(stored),
        )

        self.assertIn("-0.5%ポイント", result["answer"])
        self.assertIn("-0.6%ポイント", result["answer"])
        self.assertNotIn("変更後", result["answer"])
        completion.assert_not_called()

    def test_specific_feature_answer_excludes_other_changes_and_total(self) -> None:
        snapshot = _snapshot()
        stored = _current_result(snapshot)

        result = generate_simulation_structured_answer(
            api_key="secret",
            message="住宅はどのように変更しましたか？",
            current_region="水戸市",
            current_target="人口増減率",
            completion=Mock(side_effect=AssertionError("LLM must not run")),
            snapshotter=lambda: snapshot,
            current_version=lambda: context_version_for_snapshot(snapshot),
            result_loader=lambda: copy.deepcopy(stored),
        )

        self.assertIn("住宅", result["answer"])
        self.assertIn("10%", result["answer"])
        self.assertIn("0.2%ポイント", result["answer"])
        self.assertNotIn("PC1", result["answer"])
        self.assertNotIn("0.3", result["answer"])
        self.assertEqual(len(result["citations"]), 1)

    def test_changed_inputs_and_prediction_delta_use_multiple_capabilities(self) -> None:
        snapshot = _snapshot()
        stored = _current_result(snapshot)

        def completion(**kwargs):
            request = json.loads(kwargs["user_prompt"])
            facts = request["facts"]["facts"]
            feature = next(fact for fact in facts if fact["values"].get("feature") == "住宅")
            delta = next(
                fact for fact in facts
                if fact["capability_name"] == "get_simulation_prediction_delta"
            )
            return json.dumps({
                "context_version": request["facts"]["context_version"],
                "claims": [
                    {
                        "text": "説明変数は住宅で、10%変更しています。",
                        "fact_ids": [feature["fact_id"]],
                    },
                    {
                        "text": "モデルの予測変化量は0.3%ポイントです。",
                        "fact_ids": [delta["fact_id"]],
                    },
                ],
            }, ensure_ascii=False)

        result = generate_simulation_structured_answer(
            api_key="secret",
            message="何を変更して予測値がどれだけ増えたの？",
            current_region="水戸市",
            current_target="人口増減率",
            completion=completion,
            snapshotter=lambda: snapshot,
            current_version=lambda: context_version_for_snapshot(snapshot),
            result_loader=lambda: copy.deepcopy(stored),
        )

        self.assertIn("住宅", result["answer"])
        self.assertIn("0.3", result["answer"])
        self.assertEqual(result["omitted_claim_count"], 0)
        self.assertEqual(len(result["citations"]), 3)

    def test_factual_before_after_ignores_model_output(self) -> None:
        snapshot = _snapshot()
        stored = _current_result(snapshot)
        result = generate_simulation_structured_answer(
            api_key="secret",
            message="変更前と変更後の予測値を教えて",
            current_region="水戸市",
            current_target="人口増減率",
            completion=_answer_first_fact(
                "変更前の予測値は-0.2%ポイント、変更後の試算値は-0.5%ポイントです。"
            ),
            snapshotter=lambda: snapshot,
            current_version=lambda: context_version_for_snapshot(snapshot),
            result_loader=lambda: copy.deepcopy(stored),
        )

        self.assertEqual(result["omitted_claim_count"], 0)
        self.assertIn("変更前のモデル予測値は-0.5%ポイント", result["answer"])
        self.assertIn("変更後の試算値は-0.2%ポイント", result["answer"])

    def test_factual_before_after_always_includes_prediction_context_and_unit(self) -> None:
        snapshot = _snapshot()
        stored = _current_result(snapshot)
        for text in ("変更前は-0.5%ポイントです。", "変更前の予測値は-0.5です。"):
            with self.subTest(text=text):
                result = generate_simulation_structured_answer(
                    api_key="secret",
                    message="変更前と変更後の予測値を教えて",
                    current_region="水戸市",
                    current_target="人口増減率",
                    completion=_answer_first_fact(text),
                    snapshotter=lambda: snapshot,
                    current_version=lambda: context_version_for_snapshot(snapshot),
                    result_loader=lambda: copy.deepcopy(stored),
                )
                self.assertEqual(result["omitted_claim_count"], 0)
                self.assertIn("モデル予測値", result["answer"])
                self.assertIn("%ポイント", result["answer"])

    def test_policy_guarantee_is_removed(self) -> None:
        snapshot = _snapshot()
        stored = _current_result(snapshot)
        result = generate_simulation_structured_answer(
            api_key="secret",
            message="予測変化量を説明して",
            current_region="水戸市",
            current_target="人口増減率",
            completion=_answer_first_fact("この予測変化量は政策効果を保証します。"),
            snapshotter=lambda: snapshot,
            current_version=lambda: context_version_for_snapshot(snapshot),
            result_loader=lambda: copy.deepcopy(stored),
        )

        self.assertEqual(result["omitted_claim_count"], 1)

    def test_replaced_scenario_is_rejected_even_when_analysis_version_is_same(self) -> None:
        snapshot = _snapshot()
        first = _current_result(snapshot)
        second = copy.deepcopy(first)
        second["delta"] = 0.4
        second["after"] = -0.1
        second["variable_effects"][0]["target_delta"] = 0.3
        loader = Mock(side_effect=[copy.deepcopy(first), copy.deepcopy(second)])

        result = generate_simulation_structured_answer(
            api_key="secret",
            message="変更前と変更後の予測値を教えて",
            current_region="水戸市",
            current_target="人口増減率",
            completion=_answer_first_fact(
                "変更前の予測値は-0.5%ポイント、変更後の試算値は-0.2%ポイントです。"
            ),
            snapshotter=lambda: snapshot,
            current_version=lambda: context_version_for_snapshot(snapshot),
            result_loader=loader,
        )

        self.assertIn("更新", result["answer"])
        self.assertEqual(result["citations"], [])

    def test_missing_stale_and_mismatched_results_are_explicit(self) -> None:
        snapshot = _snapshot()
        valid = _current_result(snapshot)
        stale = copy.deepcopy(valid)
        stale["context_version"] = "old"
        cases = (
            (None, "保存済み", None, None),
            (stale, "再実行", None, None),
            (valid, "地域", "日立市", "人口増減率"),
            (valid, "目的変数", "水戸市", "社会増減率"),
        )
        for stored, expected, region, target in cases:
            with self.subTest(expected=expected):
                result = generate_simulation_structured_answer(
                    api_key="secret",
                    message="結果を説明して",
                    current_region=region,
                    current_target=target,
                    completion=Mock(side_effect=AssertionError("LLM must not run")),
                    snapshotter=lambda: snapshot,
                    result_loader=lambda stored=stored: copy.deepcopy(stored),
                )
                self.assertIn(expected, result["answer"])

    def test_scope_only_returns_specific_clarification_without_llm(self) -> None:
        snapshot = _snapshot()
        stored = _current_result(snapshot)
        completion = Mock(side_effect=AssertionError("LLM must not run"))

        result = generate_simulation_structured_answer(
            api_key="secret",
            message="シミュレーションについて質問したい",
            current_region="水戸市",
            current_target="人口増減率",
            completion=completion,
            snapshotter=lambda: snapshot,
            result_loader=lambda: copy.deepcopy(stored),
        )

        self.assertEqual(result["answer_mode"], "simulation_clarification")
        self.assertIn("どの内容", result["answer"])
        completion.assert_not_called()

    def test_unknown_change_names_return_catalog_candidates(self) -> None:
        snapshot = _snapshot()
        stored = _current_result(snapshot)
        result = generate_simulation_structured_answer(
            api_key="secret",
            message="所得はどう変更しましたか？",
            current_region="水戸市",
            current_target="人口増減率",
            completion=Mock(side_effect=AssertionError("LLM must not run")),
            snapshotter=lambda: snapshot,
            result_loader=lambda: copy.deepcopy(stored),
        )

        self.assertEqual(result["answer_mode"], "simulation_clarification")
        self.assertIn("所得", result["answer"])
        self.assertIn("住宅", result["answer"])
        self.assertIn("PC1", result["answer"])

    def test_empty_changes_still_answer_total_delta_without_clarification_loop(self) -> None:
        snapshot = _snapshot()
        stored = _current_result(snapshot)
        stored["variable_effects"] = []
        stored["pc_effects"] = []
        stored["after"] = stored["baseline"]["predicted"]
        stored["delta"] = 0.0

        result = generate_simulation_structured_answer(
            api_key="secret",
            message="何を変更して予測値がどれだけ変わったの？",
            current_region="水戸市",
            current_target="人口増減率",
            completion=Mock(side_effect=AssertionError("LLM must not run")),
            snapshotter=lambda: snapshot,
            current_version=lambda: context_version_for_snapshot(snapshot),
            result_loader=lambda: copy.deepcopy(stored),
        )

        self.assertEqual(result["answer_mode"], "simulation_structured")
        self.assertIn("変更された説明変数・主成分はありません", result["answer"])
        self.assertIn("変化はありません", result["answer"])
        self.assertEqual(len(result["citations"]), 1)

    def test_invalid_interpretive_output_falls_back_to_fact_answer(self) -> None:
        snapshot = _snapshot()
        stored = _current_result(snapshot)

        result = generate_simulation_structured_answer(
            api_key="secret",
            message="この試算結果をどう解釈すればよいですか？",
            current_region="水戸市",
            current_target="人口増減率",
            completion=Mock(return_value="not-json"),
            snapshotter=lambda: snapshot,
            current_version=lambda: context_version_for_snapshot(snapshot),
            result_loader=lambda: copy.deepcopy(stored),
        )

        self.assertIn("変更前のモデル予測値", result["answer"])
        self.assertIn("住宅", result["answer"])
        self.assertIn("PC1", result["answer"])
        self.assertIn("総変化量", result["answer"])
        self.assertEqual(result["omitted_claim_count"], 0)


if __name__ == "__main__":
    unittest.main()
