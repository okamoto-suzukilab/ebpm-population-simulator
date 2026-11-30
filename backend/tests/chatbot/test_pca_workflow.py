from __future__ import annotations

import json
import os
import unittest
from unittest.mock import Mock, patch

from app.services.chatbot import chat
from app.services.chatbot.context import AnalysisSnapshot, context_version_for_snapshot
from app.services.chatbot.pca_structured_chat import generate_pca_structured_answer
from app.services.chatbot.pca_workflow import (
    MAX_GENERATION_ATTEMPTS,
    PcaWorkflowContext,
    generate_pca_workflow_answer,
    get_pca_workflow,
    run_pca_workflow,
)
from app.services.chatbot.planner.models import Operation, OperationPlan
from app.services.chatbot.planner.question_planner import (
    QuestionPlanningResult,
    QuestionPlanningStatus,
)
from app.services.chatbot.planner.validation import (
    PlanValidationError,
    PlanValidationResult,
    validate_operation_plan,
)


def _snapshot(*, with_result: bool = True) -> AnalysisSnapshot:
    return AnalysisSnapshot(
        dataframe=None,
        cause_dataframe=None,
        pca_result=(
            {
                "regions": ["水戸市", "つくば市", "日立市"],
                "columns": ["人口", "住宅", "所得"],
                "scores": [[2.0, -1.0], [0.0, 0.0], [-2.0, 1.0]],
                "components": [[0.5, -0.2, 0.3], [-0.1, 0.7, 0.2]],
                "explained_variance_ratio": [0.6, 0.3],
                "cumulative_explained_variance": [0.6, 0.9],
                "n_samples": 3,
                "n_features": 3,
            }
            if with_result
            else None
        ),
        pca_components_count=2,
        pca_labels={"PC1": "都市性"},
        impact_result=None,
    )


def _plan() -> OperationPlan:
    return OperationPlan(
        screen="pca",
        operations=(
            Operation(action="select", object="pca_component", values=(1,)),
            Operation(action="rank", metric="mixing_ratio", limit=2),
            Operation(action="explain", aspects=("meaning", "variance")),
        ),
        knowledge_types=("analysis_result", "analysis_method"),
    )


def _planning() -> QuestionPlanningResult:
    plan = _plan()
    validation = validate_operation_plan(plan)
    assert validation.valid
    return QuestionPlanningResult(
        status=QuestionPlanningStatus.READY,
        plan=plan,
        capability_names=validation.capability_names,
    )


def _grounded_completion(**kwargs) -> str:
    request = json.loads(kwargs["user_prompt"])
    facts = request["facts"]["facts"]
    details = next(
        fact for fact in facts if fact["capability_name"] == "get_pca_component_details"
    )
    feature = next(
        fact for fact in facts if fact["capability_name"] == "get_pca_top_features"
    )
    return json.dumps(
        {
            "context_version": request["facts"]["context_version"],
            "claims": [
                {"text": "PC1の寄与率は60%です。", "fact_ids": [details["fact_id"]]},
                {"text": "混合比率の最上位は人口です。", "fact_ids": [feature["fact_id"]]},
            ],
            "suggested_questions": ["PC2の寄与率は？"],
        },
        ensure_ascii=False,
    )


class PcaWorkflowTest(unittest.TestCase):
    def setUp(self) -> None:
        flag = patch.dict(os.environ, {"CHATBOT_AGENT_ENABLED": "false"})
        flag.start()
        self.addCleanup(flag.stop)

    def test_success_response_matches_existing_pipeline(self) -> None:
        snapshot = _snapshot()
        kwargs = {
            "api_key": "secret",
            "message": "PC1の上位項目と意味を教えて",
            "current_region": "水戸市",
            "planner": Mock(return_value=_planning()),
            "completion": _grounded_completion,
            "snapshotter": lambda: snapshot,
            "current_version": lambda: context_version_for_snapshot(snapshot),
        }
        expected = generate_pca_structured_answer(**kwargs)
        actual = generate_pca_workflow_answer(**kwargs)

        self.assertEqual(actual, expected)

    def test_success_path_is_ordered_and_secret_is_not_state(self) -> None:
        snapshot = _snapshot()
        state = run_pca_workflow(
            api_key="secret-that-must-not-enter-state",
            message="PC1の上位項目と意味を教えて",
            planner=Mock(return_value=_planning()),
            completion=_grounded_completion,
            snapshotter=lambda: snapshot,
            current_version=lambda: context_version_for_snapshot(snapshot),
        )

        self.assertEqual(
            state["visited_nodes"],
            (
                "route",
                "load_context",
                "plan",
                "validate",
                "execute",
                "facts",
                "generate",
                "claim_validation",
            ),
        )
        self.assertEqual(state["terminal_reason"], "success")
        self.assertEqual(state["generation_attempts"], 1)
        self.assertNotIn("api_key", state)
        self.assertNotIn("secret-that-must-not-enter-state", repr(state))

    def test_general_knowledge_and_missing_analysis_match_existing_pipeline(self) -> None:
        for message, snapshot in (
            ("主成分分析の寄与率とは何ですか？", _snapshot()),
            ("PC1の寄与率は何％ですか？", _snapshot(with_result=False)),
        ):
            with self.subTest(message=message):
                kwargs = {
                    "api_key": "key",
                    "message": message,
                    "planner": Mock(),
                    "completion": Mock(),
                    "snapshotter": lambda snapshot=snapshot: snapshot,
                }
                self.assertEqual(
                    generate_pca_workflow_answer(**kwargs),
                    generate_pca_structured_answer(**kwargs),
                )

    def test_invalid_plan_stops_before_handlers_and_execution(self) -> None:
        snapshot = _snapshot()
        handler_builder = Mock()
        executor = Mock()
        invalid = PlanValidationResult(
            errors=(PlanValidationError("missing_required_arguments", 1, "component"),),
            invocations=(),
        )
        context = PcaWorkflowContext(
            api_key="key",
            model="test-model",
            planner=Mock(return_value=_planning()),
            completion=Mock(),
            snapshotter=lambda: snapshot,
            current_version=lambda: context_version_for_snapshot(snapshot),
            plan_validator=Mock(return_value=invalid),
            handler_builder=handler_builder,
            executor=executor,
        )

        state = run_pca_workflow(
            api_key="key",
            message="PC1は？",
            context=context,
        )

        self.assertEqual(state["terminal_reason"], "validation_error")
        self.assertEqual(state["visited_nodes"], ("route", "load_context", "plan", "validate"))
        handler_builder.assert_not_called()
        executor.assert_not_called()
        context.completion.assert_not_called()

    def test_invalid_json_retries_once_then_uses_safe_fallback(self) -> None:
        snapshot = _snapshot()
        completion = Mock(return_value="not-json private provider output")
        state = run_pca_workflow(
            api_key="key",
            message="PC1は？",
            planner=Mock(return_value=_planning()),
            completion=completion,
            snapshotter=lambda: snapshot,
            current_version=lambda: context_version_for_snapshot(snapshot),
        )

        self.assertEqual(completion.call_count, MAX_GENERATION_ATTEMPTS)
        self.assertEqual(state["generation_attempts"], MAX_GENERATION_ATTEMPTS)
        self.assertEqual(state["terminal_reason"], "safe_fallback")
        self.assertEqual(state["visited_nodes"].count("generate"), MAX_GENERATION_ATTEMPTS)
        self.assertEqual(state["visited_nodes"].count("claim_validation"), MAX_GENERATION_ATTEMPTS)
        self.assertEqual(state["visited_nodes"][-1], "fallback")
        self.assertNotIn("private provider output", state["response"]["answer"])

    def test_second_generation_receives_validation_feedback_and_can_recover(self) -> None:
        snapshot = _snapshot()
        prompts: list[str] = []

        def completion(**kwargs) -> str:
            prompts.append(kwargs["user_prompt"])
            return "not-json" if len(prompts) == 1 else _grounded_completion(**kwargs)

        state = run_pca_workflow(
            api_key="key",
            message="PC1は？",
            planner=Mock(return_value=_planning()),
            completion=completion,
            snapshotter=lambda: snapshot,
            current_version=lambda: context_version_for_snapshot(snapshot),
        )

        self.assertEqual(state["terminal_reason"], "success")
        self.assertEqual(state["generation_attempts"], 2)
        self.assertIn("invalid_structured_answer", prompts[1])

    def test_ungrounded_claim_retries_once_with_claim_feedback(self) -> None:
        snapshot = _snapshot()
        prompts: list[str] = []

        def completion(**kwargs) -> str:
            prompts.append(kwargs["user_prompt"])
            if len(prompts) > 1:
                return _grounded_completion(**kwargs)
            request = json.loads(kwargs["user_prompt"])
            return json.dumps(
                {
                    "context_version": request["facts"]["context_version"],
                    "claims": [
                        {"text": "根拠のない回答です。", "fact_ids": ["pca:unknown"]}
                    ],
                },
                ensure_ascii=False,
            )

        state = run_pca_workflow(
            api_key="key",
            message="PC1は？",
            planner=Mock(return_value=_planning()),
            completion=completion,
            snapshotter=lambda: snapshot,
            current_version=lambda: context_version_for_snapshot(snapshot),
        )

        self.assertEqual(state["terminal_reason"], "success")
        self.assertEqual(state["generation_attempts"], 2)
        self.assertIn("unknown_fact_id", prompts[1])

    def test_graph_is_cached_and_has_no_checkpointer(self) -> None:
        first = get_pca_workflow()
        self.assertIs(first, get_pca_workflow())
        self.assertIsNone(first.checkpointer)

    def test_feature_flag_is_off_by_default_and_selects_graph_only_when_enabled(self) -> None:
        structured = {"answer": "legacy", "answer_mode": "pca_structured"}
        graph = {"answer": "graph", "answer_mode": "pca_structured"}
        with (
            patch.dict(chat.os.environ, {"CHATBOT_AGENT_ENABLED": "false"}, clear=True),
            patch.object(chat, "generate_pca_structured_answer", return_value=structured) as legacy,
            patch.object(chat, "_generate_pca_workflow_answer", return_value=graph) as workflow,
        ):
            self.assertIs(
                chat.generate_chat_answer("key", "PC1は？", ui_context={"screen": "pca"}),
                structured,
            )
        legacy.assert_called_once()
        workflow.assert_not_called()

        with (
            patch.dict(chat.os.environ, {"LANGGRAPH_CHAT_ENABLED": "true"}),
            patch.object(chat, "generate_pca_structured_answer") as legacy,
            patch.object(chat, "_generate_pca_workflow_answer", return_value=graph) as workflow,
        ):
            self.assertIs(
                chat.generate_chat_answer("key", "PC1は？", ui_context={"screen": "pca"}),
                graph,
            )
        legacy.assert_not_called()
        workflow.assert_called_once()

    def test_existing_pca_rollback_flag_takes_priority_over_graph_flag(self) -> None:
        with (
            patch.dict(
                chat.os.environ,
                {
                    "PCA_STRUCTURED_CHAT_ENABLED": "false",
                    "LANGGRAPH_CHAT_ENABLED": "true",
                },
            ),
            patch.object(chat, "_generate_pca_workflow_answer") as workflow,
            patch.object(chat, "generate_pca_structured_answer") as structured,
        ):
            result = chat.generate_chat_answer(
                "key",
                "第一主成分の主な内容は？",
                ui_context={"screen": "pca"},
            )

        workflow.assert_not_called()
        structured.assert_not_called()
        self.assertIn("画面と地域", result["answer"])

    def test_manual_question_never_enters_graph_even_when_enabled(self) -> None:
        with (
            patch.dict(chat.os.environ, {"LANGGRAPH_CHAT_ENABLED": "true"}),
            patch.object(chat, "_generate_pca_workflow_answer") as workflow,
            patch.object(chat, "OpenAI", side_effect=RuntimeError("manual path reached")),
        ):
            with self.assertRaisesRegex(RuntimeError, "manual path reached"):
                chat.generate_chat_answer(
                    "key",
                    "PCA画面の操作方法を教えて",
                    ui_context={"screen": "pca"},
                )

        workflow.assert_not_called()


if __name__ == "__main__":
    unittest.main()
