"""Deterministic LangGraph orchestration for structured PCA answers."""

from __future__ import annotations

import json
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from functools import lru_cache
from typing import Any, Literal, TypedDict

from langgraph.graph import END, START, StateGraph
from langgraph.runtime import Runtime
from pydantic import ValidationError

from app.services.chatbot.context import (
    AnalysisSnapshot,
    context_version_for_snapshot,
    current_context_version,
    snapshot_analysis_state,
)
from app.services.chatbot.pca_structured_chat import (
    MAX_ANSWER_FACTS,
    PCA_ANSWER_PROMPT,
    CompletionCallable,
    ContextVersionCallable,
    PlanningCallable,
    SnapshotCallable,
    _answer_request,
    _base_response,
    _cited_facts,
    _clarification_response,
    _fact_label,
    _follows_pca_clarification,
    _general_interpretation_response,
    _safe_execution_error,
    _unique_text,
)
from app.services.chatbot.planner.execution import (
    OperationPlanExecution,
    PlanExecutionError,
    execute_operation_plan,
)
from app.services.chatbot.planner.facts import (
    CapabilityFactPack,
    FactBuildError,
    build_capability_fact_pack,
)
from app.services.chatbot.planner.pca_capabilities import build_pca_capability_handlers
from app.services.chatbot.planner.pca_knowledge import classify_pca_knowledge_question
from app.services.chatbot.planner.question_planner import QuestionPlanningResult, plan_pca_question
from app.services.chatbot.planner.validation import PlanValidationResult, validate_operation_plan
from app.services.chatbot.structured_answer import (
    STALE_CONTEXT_FALLBACK,
    UNGROUNDED_ANSWER_FALLBACK,
    StructuredAnswerDraft,
    StructuredAnswerValidation,
    parse_structured_answer,
    validate_structured_answer,
)
from app.services.chatbot.workflow_observer import (
    NOOP_WORKFLOW_OBSERVER,
    WorkflowObserver,
    workflow_observer_from_environment,
)
from app.services.llm.client import chat_completion
from app.services.llm.model_policy import DEFAULT_MODEL
from app.services.llm.prompt_registry import PromptContract


MAX_GENERATION_ATTEMPTS = 2
GRAPH_RECURSION_LIMIT = 20
WORKFLOW_TRACE_VERSION = "pca-workflow-v1"

TerminalReason = Literal[
    "general_guidance",
    "missing_analysis",
    "validation_error",
    "execution_error",
    "clarification",
    "fact_error",
    "empty_facts",
    "success",
    "safe_fallback",
]

HandlerBuilder = Callable[..., Mapping[str, Callable[..., object]]]
PlanExecutor = Callable[..., OperationPlanExecution]
FactBuilder = Callable[..., CapabilityFactPack]
PlanValidator = Callable[..., PlanValidationResult]
AnswerParser = Callable[[str], StructuredAnswerDraft]
ClaimValidator = Callable[..., StructuredAnswerValidation]


@dataclass(frozen=True, slots=True)
class PcaWorkflowContext:
    """Request-scoped dependencies; secrets never enter graph state."""

    api_key: str
    model: str
    planner: PlanningCallable
    completion: CompletionCallable
    snapshotter: SnapshotCallable
    current_version: ContextVersionCallable
    plan_validator: PlanValidator = validate_operation_plan
    handler_builder: HandlerBuilder = build_pca_capability_handlers
    executor: PlanExecutor = execute_operation_plan
    fact_builder: FactBuilder = build_capability_fact_pack
    answer_parser: AnswerParser = parse_structured_answer
    claim_validator: ClaimValidator = validate_structured_answer
    observer: WorkflowObserver = NOOP_WORKFLOW_OBSERVER


class PcaWorkflowState(TypedDict, total=False):
    message: str
    current_region: str | None
    history: tuple[Mapping[str, object], ...]
    snapshot: AnalysisSnapshot
    context_version: str
    planning: QuestionPlanningResult
    plan_validation: PlanValidationResult
    execution: OperationPlanExecution
    fact_pack: CapabilityFactPack
    draft: StructuredAnswerDraft | None
    checked_answer: StructuredAnswerValidation
    generation_attempts: int
    validation_feedback: tuple[str, ...]
    response: dict[str, Any]
    terminal_reason: TerminalReason
    visited_nodes: tuple[str, ...]


def _visited(state: PcaWorkflowState, node: str) -> tuple[str, ...]:
    return (*state.get("visited_nodes", ()), node)


def _terminal_response(
    answer: str,
    *,
    context_version: str,
    caveat: str,
) -> dict[str, Any]:
    response = _base_response(answer, answer_mode="pca_structured")
    response["caveats"] = [caveat]
    response["context_version"] = context_version
    return response


def _route_node(
    state: PcaWorkflowState,
    runtime: Runtime[PcaWorkflowContext],
) -> dict[str, object]:
    del runtime
    message = state["message"]
    aspect = classify_pca_knowledge_question(message)
    result: dict[str, object] = {"visited_nodes": _visited(state, "route")}
    if aspect is not None:
        result.update(
            response=_general_interpretation_response(
                message,
                context_version=None,
                aspect=aspect,
            ),
            terminal_reason="general_guidance",
        )
    return result


def _load_context_node(
    state: PcaWorkflowState,
    runtime: Runtime[PcaWorkflowContext],
) -> dict[str, object]:
    snapshot = runtime.context.snapshotter()
    result: dict[str, object] = {
        "snapshot": snapshot,
        "visited_nodes": _visited(state, "load_context"),
    }
    if snapshot.pca_result is None:
        result.update(
            response=_base_response(
                "PCA分析が未実行のため回答できません。先にPCAを実行してください。",
                answer_mode="pca_structured",
            ),
            terminal_reason="missing_analysis",
        )
    else:
        result["context_version"] = context_version_for_snapshot(snapshot)
    return result


def _plan_node(
    state: PcaWorkflowState,
    runtime: Runtime[PcaWorkflowContext],
) -> dict[str, object]:
    snapshot = state["snapshot"]
    components = snapshot.pca_result.get("components") if snapshot.pca_result else ()
    planning = runtime.context.planner(
        api_key=runtime.context.api_key,
        question=state["message"],
        current_region=state.get("current_region"),
        available_components=tuple(range(1, len(components or ()) + 1)),
        history=state.get("history", ()),
        model=runtime.context.model,
    )
    return {"planning": planning, "visited_nodes": _visited(state, "plan")}


def _validate_node(
    state: PcaWorkflowState,
    runtime: Runtime[PcaWorkflowContext],
) -> dict[str, object]:
    planning = state["planning"]
    validation = runtime.context.plan_validator(planning.plan)
    result: dict[str, object] = {
        "plan_validation": validation,
        "visited_nodes": _visited(state, "validate"),
    }
    if not validation.valid or validation.capability_names != planning.capability_names:
        result.update(
            response=_terminal_response(
                "質問の実行計画を安全に確認できなかったため、回答を控えました。もう一度質問してください。",
                context_version=state["context_version"],
                caveat="plan_validation_failed",
            ),
            terminal_reason="validation_error",
        )
    return result


def _execute_node(
    state: PcaWorkflowState,
    runtime: Runtime[PcaWorkflowContext],
) -> dict[str, object]:
    validation = state.get("plan_validation")
    if validation is None or not validation.valid:
        raise RuntimeError("validated plan is required before execution")

    snapshot = state["snapshot"]
    context_version = state["context_version"]
    result: dict[str, object] = {"visited_nodes": _visited(state, "execute")}
    try:
        handlers = runtime.context.handler_builder(
            snapshot.pca_result,
            selected_count=snapshot.pca_components_count,
            labels=snapshot.pca_labels,
        )
        execution = runtime.context.executor(state["planning"].plan, handlers)
    except PlanExecutionError as exc:
        result.update(
            response=_safe_execution_error(exc, context_version=context_version),
            terminal_reason="execution_error",
        )
        return result
    except ValueError:
        result.update(
            response=_terminal_response(
                "現在のPCA結果を読み取れませんでした。PCAを再実行してから、もう一度質問してください。",
                context_version=context_version,
                caveat="invalid_pca_result",
            ),
            terminal_reason="execution_error",
        )
        return result

    planning = state["planning"]
    result["execution"] = execution
    if not planning.ready and _follows_pca_clarification(state.get("history", ())):
        result.update(
            response=_general_interpretation_response(
                state["message"],
                context_version=context_version,
            ),
            terminal_reason="general_guidance",
        )
    elif not planning.ready:
        result.update(
            response=_clarification_response(execution, context_version=context_version),
            terminal_reason="clarification",
        )
    elif tuple(item.capability_name for item in execution.capabilities) != planning.capability_names:
        result.update(
            response=_terminal_response(
                "質問の実行計画を安全に確認できなかったため、回答を控えました。もう一度質問してください。",
                context_version=context_version,
                caveat="execution_target_mismatch",
            ),
            terminal_reason="validation_error",
        )
    return result


def _facts_node(
    state: PcaWorkflowState,
    runtime: Runtime[PcaWorkflowContext],
) -> dict[str, object]:
    context_version = state["context_version"]
    result: dict[str, object] = {"visited_nodes": _visited(state, "facts")}
    try:
        fact_pack = runtime.context.fact_builder(
            state["execution"],
            context_version=context_version,
            max_facts=MAX_ANSWER_FACTS,
        )
    except FactBuildError as exc:
        result.update(
            response=_terminal_response(
                "回答に必要なPCA根拠が上限または形式の条件を満たしませんでした。質問範囲を絞ってください。",
                context_version=context_version,
                caveat=exc.code,
            ),
            terminal_reason="fact_error",
        )
        return result

    result["fact_pack"] = fact_pack
    if not fact_pack.facts:
        response = _base_response(
            "質問に対応するPCA結果がありませんでした。対象を具体的にして、もう一度質問してください。",
            answer_mode="pca_clarification",
        )
        response["context_version"] = context_version
        result.update(response=response, terminal_reason="empty_facts")
    return result


def _generate_node(
    state: PcaWorkflowState,
    runtime: Runtime[PcaWorkflowContext],
) -> dict[str, object]:
    attempts = state.get("generation_attempts", 0) + 1
    user_prompt = _answer_request(state["message"], state["planning"], state["fact_pack"])
    feedback = state.get("validation_feedback", ())
    if feedback:
        request = json.loads(user_prompt)
        request["retry_validation_feedback"] = list(feedback)
        request["retry_instruction"] = "事実を追加せず、検証不採用になった箇所だけを修正する"
        user_prompt = json.dumps(request, ensure_ascii=False, separators=(",", ":"))
    raw_answer = runtime.context.completion(
        api_key=runtime.context.api_key,
        model=runtime.context.model,
        prompt=PCA_ANSWER_PROMPT,
        user_prompt=user_prompt,
    )
    result: dict[str, object] = {
        "generation_attempts": attempts,
        "visited_nodes": _visited(state, "generate"),
        "draft": None,
    }
    try:
        result["draft"] = runtime.context.answer_parser(raw_answer)
        result["validation_feedback"] = ()
    except (TypeError, ValueError, ValidationError):
        result["validation_feedback"] = ("invalid_structured_answer",)
    return result


def _claim_validation_node(
    state: PcaWorkflowState,
    runtime: Runtime[PcaWorkflowContext],
) -> dict[str, object]:
    result: dict[str, object] = {"visited_nodes": _visited(state, "claim_validation")}
    draft = state.get("draft")
    if draft is None:
        return result

    checked = runtime.context.claim_validator(
        draft,
        state["fact_pack"],
        current_context_version=runtime.context.current_version(),
    )
    result["checked_answer"] = checked
    if checked.fallback_answer == UNGROUNDED_ANSWER_FALLBACK:
        result["validation_feedback"] = tuple(
            dict.fromkeys(item.code for item in checked.rejected_claims)
        ) or ("ungrounded_answer",)
        return result

    cited_facts = _cited_facts(state["fact_pack"], checked.fact_ids)
    response = _base_response(checked.answer, answer_mode="pca_structured")
    response["citations"] = [
        {"id": fact.fact_id, "label": _fact_label(fact)} for fact in cited_facts
    ]
    response["caveats"] = _unique_text(
        [limitation for fact in cited_facts for limitation in fact.limitations]
    )
    response["suggested_questions"] = list(draft.suggested_questions[:3])
    response["context_version"] = state["context_version"]
    response["omitted_claim_count"] = len(checked.rejected_claims)
    result.update(
        response=response,
        terminal_reason="safe_fallback" if checked.fallback_answer == STALE_CONTEXT_FALLBACK else "success",
    )
    return result


def _fallback_node(
    state: PcaWorkflowState,
    runtime: Runtime[PcaWorkflowContext],
) -> dict[str, object]:
    del runtime
    feedback = state.get("validation_feedback", ())
    invalid_format = feedback == ("invalid_structured_answer",)
    return {
        "response": _terminal_response(
            (
                "回答の形式を安全に確認できませんでした。対象を具体的にして、もう一度質問してください。"
                if invalid_format
                else UNGROUNDED_ANSWER_FALLBACK
            ),
            context_version=state["context_version"],
            caveat="invalid_structured_answer" if invalid_format else "ungrounded_answer",
        ),
        "terminal_reason": "safe_fallback",
        "visited_nodes": _visited(state, "fallback"),
    }


def _next_unless_terminal(state: PcaWorkflowState) -> Literal["continue", "end"]:
    return "end" if state.get("response") is not None else "continue"


def _after_claim_validation(state: PcaWorkflowState) -> Literal["end", "retry", "fallback"]:
    if state.get("response") is not None:
        return "end"
    if state.get("generation_attempts", 0) < MAX_GENERATION_ATTEMPTS:
        return "retry"
    return "fallback"


def _observed_node(
    name: str,
    node: Callable[..., dict[str, object]],
) -> Callable[..., dict[str, object]]:
    def observed(
        state: PcaWorkflowState,
        runtime: Runtime[PcaWorkflowContext],
    ) -> dict[str, object]:
        return runtime.context.observer.observe(
            name,
            span_type="TASK",
            inputs=state,
            operation=lambda: node(state, runtime),
            attributes={"workflow.version": WORKFLOW_TRACE_VERSION},
        )

    return observed


def _observed_completion(
    observer: WorkflowObserver,
    completion: CompletionCallable,
) -> CompletionCallable:
    def observed(
        *,
        api_key: str,
        model: str,
        prompt: PromptContract,
        user_prompt: str,
    ) -> str:
        return observer.observe(
            prompt.name,
            span_type="CHAT_MODEL",
            inputs={
                "model": model,
                "prompt_name": prompt.name,
                "system_prompt": prompt.system_prompt,
                "user_prompt": user_prompt,
                "max_tokens": prompt.max_tokens,
                "temperature": prompt.temperature,
                "response_format": prompt.response_format,
            },
            operation=lambda: completion(
                api_key=api_key,
                model=model,
                prompt=prompt,
                user_prompt=user_prompt,
            ),
            attributes={"prompt.name": prompt.name},
        )

    return observed


def _planner_with_completion(
    planner: PlanningCallable,
    completion: CompletionCallable,
) -> PlanningCallable:
    if planner is not plan_pca_question:
        return planner

    def observed(**kwargs: Any) -> QuestionPlanningResult:
        return plan_pca_question(**kwargs, completion=completion)

    return observed


@lru_cache(maxsize=1)
def get_pca_workflow():
    """Compile the stateless graph once; intentionally no checkpointer."""

    builder = StateGraph(PcaWorkflowState, context_schema=PcaWorkflowContext)
    builder.add_node("route", _observed_node("route", _route_node))
    builder.add_node("load_context", _observed_node("load_context", _load_context_node))
    builder.add_node("plan", _observed_node("plan", _plan_node))
    builder.add_node("validate", _observed_node("validate", _validate_node))
    builder.add_node("execute", _observed_node("execute", _execute_node))
    builder.add_node("facts", _observed_node("facts", _facts_node))
    builder.add_node("generate", _observed_node("generate", _generate_node))
    builder.add_node(
        "claim_validation",
        _observed_node("claim_validation", _claim_validation_node),
    )
    builder.add_node("fallback", _observed_node("fallback", _fallback_node))

    builder.add_edge(START, "route")
    builder.add_conditional_edges(
        "route", _next_unless_terminal, {"continue": "load_context", "end": END}
    )
    builder.add_conditional_edges(
        "load_context", _next_unless_terminal, {"continue": "plan", "end": END}
    )
    builder.add_edge("plan", "validate")
    builder.add_conditional_edges(
        "validate", _next_unless_terminal, {"continue": "execute", "end": END}
    )
    builder.add_conditional_edges(
        "execute", _next_unless_terminal, {"continue": "facts", "end": END}
    )
    builder.add_conditional_edges(
        "facts", _next_unless_terminal, {"continue": "generate", "end": END}
    )
    builder.add_edge("generate", "claim_validation")
    builder.add_conditional_edges(
        "claim_validation",
        _after_claim_validation,
        {"end": END, "retry": "generate", "fallback": "fallback"},
    )
    builder.add_edge("fallback", END)
    return builder.compile()


def run_pca_workflow(
    *,
    api_key: str,
    message: str,
    current_region: str | None = None,
    history: Sequence[Mapping[str, object]] = (),
    model: str = DEFAULT_MODEL,
    planner: PlanningCallable = plan_pca_question,
    completion: CompletionCallable = chat_completion,
    snapshotter: SnapshotCallable = snapshot_analysis_state,
    current_version: ContextVersionCallable = current_context_version,
    context: PcaWorkflowContext | None = None,
) -> PcaWorkflowState:
    """Run one request and return internal state for contract tests/observers."""

    if not isinstance(api_key, str) or not api_key.strip():
        raise ValueError("APIキーが無効です。")
    if not isinstance(message, str) or not message.strip():
        raise ValueError("メッセージが空です。")
    if context is None:
        observer = workflow_observer_from_environment()
        traced_completion = _observed_completion(observer, completion)
        runtime_context = PcaWorkflowContext(
            api_key=api_key,
            model=model,
            planner=_planner_with_completion(planner, traced_completion),
            completion=traced_completion,
            snapshotter=snapshotter,
            current_version=current_version,
            observer=observer,
        )
    else:
        runtime_context = context

    initial_state: PcaWorkflowState = {
        "message": message.strip(),
        "current_region": current_region,
        "history": tuple(history),
        "generation_attempts": 0,
        "validation_feedback": (),
        "visited_nodes": (),
    }
    return runtime_context.observer.observe(
        "pca_workflow",
        span_type="WORKFLOW",
        inputs={
            "message": initial_state["message"],
            "current_region": current_region,
            "history": initial_state["history"],
            "model": runtime_context.model,
        },
        operation=lambda: get_pca_workflow().invoke(
            initial_state,
            context=runtime_context,
            config={"recursion_limit": GRAPH_RECURSION_LIMIT},
        ),
        attributes={
            "workflow.version": WORKFLOW_TRACE_VERSION,
            "screen": "pca",
            "prompt.answer": PCA_ANSWER_PROMPT.name,
        },
    )


def generate_pca_workflow_answer(**kwargs: Any) -> dict[str, Any]:
    """Public response-compatible LangGraph entrypoint."""

    state = run_pca_workflow(**kwargs)
    response = state.get("response")
    if response is None:
        raise RuntimeError("PCA workflow finished without a response")
    return response
