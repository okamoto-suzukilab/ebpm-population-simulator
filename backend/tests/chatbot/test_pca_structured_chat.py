from __future__ import annotations

import json
import os
import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

from app.services.chatbot import chat
from app.services.chatbot.context import AnalysisSnapshot, context_version_for_snapshot
from app.services.chatbot.pca_structured_chat import generate_pca_structured_answer
from app.services.chatbot.planner.models import Operation, OperationPlan
from app.services.chatbot.planner.question_planner import (
    QuestionPlanningResult,
    QuestionPlanningStatus,
)
from app.services.chatbot.planner.validation import validate_operation_plan


def _snapshot(*, selected_count: int = 2) -> AnalysisSnapshot:
    return AnalysisSnapshot(
        dataframe=None,
        cause_dataframe=None,
        pca_result={
            "regions": ["水戸市", "つくば市", "日立市"],
            "columns": ["人口", "住宅", "所得"],
            "scores": [[2.0, -1.0], [0.0, 0.0], [-2.0, 1.0]],
            "components": [[0.5, -0.2, 0.3], [-0.1, 0.7, 0.2]],
            "explained_variance_ratio": [0.6, 0.3],
            "cumulative_explained_variance": [0.6, 0.9],
            "n_samples": 3,
            "n_features": 3,
        },
        pca_components_count=selected_count,
        pca_labels={"PC1": "都市性"},
        impact_result=None,
    )


def _planning(plan: OperationPlan, *, ready: bool = True) -> QuestionPlanningResult:
    validation = validate_operation_plan(plan)
    assert validation.valid
    return QuestionPlanningResult(
        status=(
            QuestionPlanningStatus.READY
            if ready
            else QuestionPlanningStatus.NEEDS_CLARIFICATION
        ),
        plan=plan,
        capability_names=validation.capability_names,
    )


def _component_plan(component: int = 1) -> OperationPlan:
    return OperationPlan(
        screen="pca",
        operations=(
            Operation(action="select", object="pca_component", values=(component,)),
            Operation(action="rank", metric="mixing_ratio", limit=2),
            Operation(action="explain", aspects=("meaning", "variance")),
        ),
        knowledge_types=("analysis_result", "analysis_method"),
    )


class PcaStructuredChatTest(unittest.TestCase):
    def setUp(self) -> None:
        flag = patch.dict(os.environ, {"CHATBOT_AGENT_ENABLED": "false"})
        flag.start()
        self.addCleanup(flag.stop)

    def test_composed_plan_returns_grounded_claims_and_structured_citations(self) -> None:
        snapshot = _snapshot()
        planner = Mock(return_value=_planning(_component_plan()))

        def completion(**kwargs):
            request = json.loads(kwargs["user_prompt"])
            facts = request["facts"]["facts"]
            details = next(
                fact for fact in facts
                if fact["capability_name"] == "get_pca_component_details"
            )
            feature = next(
                fact for fact in facts
                if fact["capability_name"] == "get_pca_top_features"
            )
            return json.dumps(
                {
                    "context_version": request["facts"]["context_version"],
                    "claims": [
                        {
                            "text": "PC1の寄与率は60%です。",
                            "fact_ids": [details["fact_id"]],
                        },
                        {
                            "text": "混合比率の最上位は人口です。",
                            "fact_ids": [feature["fact_id"]],
                        },
                    ],
                    "caveats": ["使われない任意文"],
                    "suggested_questions": ["PC2の寄与率は？"],
                },
                ensure_ascii=False,
            )

        result = generate_pca_structured_answer(
            api_key="secret",
            message="PC1の上位項目と意味を教えて",
            current_region="水戸市",
            planner=planner,
            completion=completion,
            snapshotter=lambda: snapshot,
            current_version=lambda: context_version_for_snapshot(snapshot),
        )

        self.assertEqual(result["answer_mode"], "pca_structured")
        self.assertIn("寄与率は60%", result["answer"])
        self.assertIn("最上位は人口", result["answer"])
        self.assertEqual(len(result["citations"]), 2)
        self.assertTrue(all(item["id"].startswith("pca:") for item in result["citations"]))
        self.assertNotIn("使われない任意文", result["caveats"])
        self.assertTrue(any("因果関係" in item for item in result["caveats"]))
        self.assertEqual(result["omitted_claim_count"], 0)
        self.assertEqual(result["suggested_questions"], ["PC2の寄与率は？"])

    def test_unknown_fact_removes_only_that_claim(self) -> None:
        snapshot = _snapshot()

        def completion(**kwargs):
            request = json.loads(kwargs["user_prompt"])
            fact_id = request["facts"]["facts"][0]["fact_id"]
            return json.dumps(
                {
                    "context_version": request["facts"]["context_version"],
                    "claims": [
                        {"text": "根拠がある文です。", "fact_ids": [fact_id]},
                        {"text": "作られた文です。", "fact_ids": ["pca:unknown"]},
                    ],
                },
                ensure_ascii=False,
            )

        result = generate_pca_structured_answer(
            api_key="key",
            message="PC1は？",
            planner=Mock(return_value=_planning(_component_plan())),
            completion=completion,
            snapshotter=lambda: snapshot,
            current_version=lambda: context_version_for_snapshot(snapshot),
        )

        self.assertIn("根拠がある", result["answer"])
        self.assertNotIn("作られた", result["answer"])
        self.assertEqual(result["omitted_claim_count"], 1)

    def test_region_score_question_is_grounded_end_to_end(self) -> None:
        snapshot = _snapshot()
        plan = OperationPlan(
            screen="pca",
            region="水戸市",
            operations=(
                Operation(action="select", object="region", values=("水戸市",)),
                Operation(action="select", object="pca_component", values=(1,)),
                Operation(action="explain", aspects=("score",)),
            ),
        )

        def completion(**kwargs):
            request = json.loads(kwargs["user_prompt"])
            fact = request["facts"]["facts"][0]
            return json.dumps(
                {
                    "context_version": request["facts"]["context_version"],
                    "claims": [
                        {
                            "text": "水戸市のPC1偏差値は62.25です。",
                            "fact_ids": [fact["fact_id"]],
                        }
                    ],
                },
                ensure_ascii=False,
            )

        result = generate_pca_structured_answer(
            api_key="key",
            message="水戸市のPC1の特徴は？",
            current_region="水戸市",
            planner=Mock(return_value=_planning(plan)),
            completion=completion,
            snapshotter=lambda: snapshot,
            current_version=lambda: context_version_for_snapshot(snapshot),
        )

        self.assertIn("62.25", result["answer"])
        self.assertEqual(len(result["citations"]), 1)
        self.assertIn("水戸市 / PC1 / 偏差値", result["citations"][0]["label"])

    def test_component_count_guidance_is_grounded_end_to_end(self) -> None:
        snapshot = _snapshot()
        plan = OperationPlan(
            screen="pca",
            operations=(
                Operation(action="aggregate", metric="cumulative_variance"),
            ),
        )

        def completion(**kwargs):
            request = json.loads(kwargs["user_prompt"])
            fact = request["facts"]["facts"][0]
            return json.dumps(
                {
                    "context_version": request["facts"]["context_version"],
                    "claims": [
                        {
                            "text": "累積寄与率70%と80%に達するのはどちら2成分です。",
                            "fact_ids": [fact["fact_id"]],
                        }
                    ],
                },
                ensure_ascii=False,
            )

        result = generate_pca_structured_answer(
            api_key="key",
            message="主成分はいくつにするべき？",
            planner=Mock(return_value=_planning(plan)),
            completion=completion,
            snapshotter=lambda: snapshot,
            current_version=lambda: context_version_for_snapshot(snapshot),
        )

        self.assertIn("70%と80%", result["answer"])
        self.assertEqual(result["omitted_claim_count"], 0)
        self.assertIn("一意に決める基準ではない", result["caveats"][0])

    def test_component_comparison_is_grounded_end_to_end(self) -> None:
        snapshot = _snapshot()
        plan = OperationPlan(
            screen="pca",
            operations=(
                Operation(action="select", object="pca_component", values=(1, 2)),
                Operation(action="compare", object="pca_component", values=(1, 2)),
            ),
        )

        def completion(**kwargs):
            request = json.loads(kwargs["user_prompt"])
            facts = request["facts"]["facts"]
            return json.dumps(
                {
                    "context_version": request["facts"]["context_version"],
                    "claims": [
                        {
                            "text": "PC1の寄与率は60%、PC2は30%です。",
                            "fact_ids": [fact["fact_id"] for fact in facts],
                        }
                    ],
                },
                ensure_ascii=False,
            )

        result = generate_pca_structured_answer(
            api_key="key",
            message="PC1とPC2の違いは？",
            planner=Mock(return_value=_planning(plan)),
            completion=completion,
            snapshotter=lambda: snapshot,
            current_version=lambda: context_version_for_snapshot(snapshot),
        )

        self.assertIn("PC1の寄与率は60%", result["answer"])
        self.assertEqual(len(result["citations"]), 2)
        self.assertEqual(result["omitted_claim_count"], 0)

    def test_changed_analysis_state_rejects_all_old_claims(self) -> None:
        snapshot = _snapshot()

        def completion(**kwargs):
            request = json.loads(kwargs["user_prompt"])
            fact_id = request["facts"]["facts"][0]["fact_id"]
            return json.dumps(
                {
                    "context_version": request["facts"]["context_version"],
                    "claims": [{"text": "古い結果です。", "fact_ids": [fact_id]}],
                },
                ensure_ascii=False,
            )

        result = generate_pca_structured_answer(
            api_key="key",
            message="PC1は？",
            planner=Mock(return_value=_planning(_component_plan())),
            completion=completion,
            snapshotter=lambda: snapshot,
            current_version=lambda: "new-version",
        )

        self.assertIn("分析結果が更新", result["answer"])
        self.assertNotIn("古い結果", result["answer"])
        self.assertEqual(result["citations"], [])
        self.assertEqual(result["omitted_claim_count"], 1)

    def test_clarification_plan_skips_answer_generation(self) -> None:
        snapshot = _snapshot()
        plan = OperationPlan(
            screen="pca",
            operations=(Operation(action="clarify"),),
        )
        completion = Mock()

        result = generate_pca_structured_answer(
            api_key="key",
            message="これは？",
            planner=Mock(return_value=_planning(plan, ready=False)),
            completion=completion,
            snapshotter=lambda: snapshot,
        )

        completion.assert_not_called()
        self.assertEqual(result["answer_mode"], "pca_clarification")
        self.assertEqual(len(result["suggested_questions"]), 3)

    def test_follow_up_after_clarification_returns_general_guidance_without_loop(self) -> None:
        snapshot = _snapshot()
        plan = OperationPlan(
            screen="pca",
            operations=(Operation(action="clarify"),),
        )
        completion = Mock()

        result = generate_pca_structured_answer(
            api_key="key",
            message="説明変数がダブっていることについて",
            history=(
                {"role": "user", "content": "これは？"},
                {
                    "role": "assistant",
                    "content": "PCA結果のどの内容を確認しますか？",
                },
            ),
            planner=Mock(return_value=_planning(plan, ready=False)),
            completion=completion,
            snapshotter=lambda: snapshot,
        )

        completion.assert_not_called()
        self.assertEqual(result["answer_mode"], "pca_general_guidance")
        self.assertIn("同じ元変数全体の組み合わせ", result["answer"])
        self.assertNotIn("PCA結果のどの内容", result["answer"])
        self.assertEqual(len(result["citations"]), 1)
        self.assertTrue(result["citations"][0]["id"].startswith("pca-method:knowledge:"))

    def test_variance_ratio_definition_answers_without_selected_component(self) -> None:
        snapshot = _snapshot()
        plan = OperationPlan(
            screen="pca",
            operations=(
                Operation(
                    action="explain",
                    object="pca_method",
                    aspects=("variance_ratio_definition",),
                ),
            ),
            knowledge_types=("analysis_method",),
        )

        def completion(**kwargs):
            request = json.loads(kwargs["user_prompt"])
            fact = request["facts"]["facts"][0]
            return json.dumps(
                {
                    "context_version": request["facts"]["context_version"],
                    "claims": [
                        {
                            "text": "寄与率は、元データ全体のばらつきを各主成分がどの程度説明するかの割合です。",
                            "fact_ids": [fact["fact_id"]],
                        },
                        {
                            "text": "例えば寄与率40%なら、全体のばらつきの40%を説明します。",
                            "fact_ids": [fact["fact_id"]],
                        },
                    ],
                },
                ensure_ascii=False,
            )

        result = generate_pca_structured_answer(
            api_key="key",
            message="主成分分析の寄与率とは何ですか？",
            planner=Mock(return_value=_planning(plan)),
            completion=completion,
            snapshotter=lambda: snapshot,
            current_version=lambda: context_version_for_snapshot(snapshot),
        )

        self.assertIn("全体のばらつき", result["answer"])
        self.assertEqual(result["omitted_claim_count"], 0)
        self.assertEqual(len(result["citations"]), 1)

    def test_general_pca_knowledge_does_not_require_analysis_result(self) -> None:
        planner = Mock()
        completion = Mock()
        snapshotter = Mock(side_effect=AssertionError("general knowledge must not read analysis state"))
        cases = (
            (
                "主成分とは何ですか？",
                "principal_component_definition",
                "複数の元変数",
            ),
            (
                "主成分分析の寄与率とは何ですか？",
                "variance_ratio_definition",
                "全体のばらつき",
            ),
            (
                "同じ変数が複数の主成分に現れるのはなぜですか？",
                "variable_overlap",
                "同じ元変数全体",
            ),
            (
                "PCAから因果関係を判断できますか？",
                "causality_limitation",
                "因果関係",
            ),
            (
                "主成分のラベル付けはどう考えますか？",
                "labeling_guidance",
                "仮の名称",
            ),
        )

        for question, aspect, expected_text in cases:
            with self.subTest(question=question):
                result = generate_pca_structured_answer(
                    api_key="test-key",
                    message=question,
                    planner=planner,
                    completion=completion,
                    snapshotter=snapshotter,
                )

                self.assertEqual(result["answer_mode"], "pca_general_guidance")
                self.assertIn(expected_text, result["answer"])
                self.assertEqual(result["context_version"], None)
                self.assertEqual(
                    result["citations"][0]["id"],
                    f"pca-method:knowledge:{aspect}",
                )
                self.assertEqual(
                    set(result),
                    {
                        "answer",
                        "sources",
                        "citations",
                        "caveats",
                        "suggested_questions",
                        "answer_mode",
                        "context_version",
                        "omitted_claim_count",
                    },
                )

        planner.assert_not_called()
        completion.assert_not_called()
        snapshotter.assert_not_called()

    def test_component_beyond_selected_count_returns_actionable_message(self) -> None:
        snapshot = _snapshot(selected_count=1)
        result = generate_pca_structured_answer(
            api_key="key",
            message="PC2は？",
            planner=Mock(return_value=_planning(_component_plan(2))),
            completion=Mock(),
            snapshotter=lambda: snapshot,
        )

        self.assertIn("選択されている主成分数を超える", result["answer"])
        self.assertEqual(result["answer_mode"], "pca_clarification")

    def test_missing_pca_result_does_not_call_language_model(self) -> None:
        snapshot = _snapshot()
        snapshot.pca_result = None
        planner = Mock()
        completion = Mock()

        result = generate_pca_structured_answer(
            api_key="key",
            message="PC1は？",
            planner=planner,
            completion=completion,
            snapshotter=lambda: snapshot,
        )

        planner.assert_not_called()
        completion.assert_not_called()
        self.assertIn("未実行", result["answer"])

    def test_result_specific_component_value_still_requires_pca_result(self) -> None:
        snapshot = _snapshot()
        snapshot.pca_result = None
        planner = Mock()
        completion = Mock()

        result = generate_pca_structured_answer(
            api_key="key",
            message="PC1の寄与率は何％ですか？",
            planner=planner,
            completion=completion,
            snapshotter=lambda: snapshot,
        )

        self.assertEqual(result["answer_mode"], "pca_structured")
        self.assertIn("未実行", result["answer"])
        planner.assert_not_called()
        completion.assert_not_called()

    def test_invalid_answer_json_is_not_displayed(self) -> None:
        snapshot = _snapshot()
        result = generate_pca_structured_answer(
            api_key="key",
            message="PC1は？",
            planner=Mock(return_value=_planning(_component_plan())),
            completion=Mock(return_value="not-json private provider output"),
            snapshotter=lambda: snapshot,
        )

        self.assertIn("形式を安全に確認", result["answer"])
        self.assertNotIn("private provider output", result["answer"])
        self.assertEqual(result["caveats"], ["invalid_structured_answer"])

    def test_chat_entry_uses_structured_path_for_pca_before_legacy_analysis(self) -> None:
        structured = {"answer": "structured", "answer_mode": "pca_structured"}
        with patch.object(chat, "generate_pca_structured_answer", return_value=structured) as generate:
            result = chat.generate_chat_answer(
                "key",
                "PC1の主な内容は？",
                ui_context={"screen": "pca", "region": "水戸市"},
            )

        self.assertIs(result, structured)
        generate.assert_called_once_with(
            api_key="key",
            message="PC1の主な内容は？",
            current_region="水戸市",
            history=(),
        )

    def test_feature_flag_can_roll_back_to_legacy_path(self) -> None:
        with (
            patch.dict(chat.os.environ, {"PCA_STRUCTURED_CHAT_ENABLED": "false"}),
            patch.object(chat, "generate_pca_structured_answer") as structured,
        ):
            result = chat.generate_chat_answer(
                "key",
                "第一主成分の主な内容は？",
                ui_context={"screen": "pca"},
            )

        structured.assert_not_called()
        self.assertIn("画面と地域", result["answer"])

    def test_pca_manual_question_uses_manual_retrieval_not_analysis_planner(self) -> None:
        llm_response = SimpleNamespace(
            choices=[SimpleNamespace(message=SimpleNamespace(content="PCA画面の操作説明です。"))]
        )
        client = SimpleNamespace(
            chat=SimpleNamespace(
                completions=SimpleNamespace(create=lambda **_kwargs: llm_response)
            )
        )
        with (
            patch.object(chat, "generate_pca_structured_answer") as structured,
            patch.object(chat, "OpenAI", return_value=client),
            patch.object(chat, "_embed_query", return_value=[1.0, 0.0]) as embed,
            patch.object(
                chat,
                "_search",
                return_value=[{"source": "manual.md", "text": "PCAの操作手順"}],
            ),
        ):
            result = chat.generate_chat_answer(
                "key",
                "PCA画面の操作方法を教えて",
                ui_context={"screen": "pca", "region": "水戸市"},
            )

        structured.assert_not_called()
        embed.assert_called_once()
        self.assertEqual(result["answer_mode"], "manual/how_to")
        self.assertEqual(result["sources"], ["manual.md"])


if __name__ == "__main__":
    unittest.main()
