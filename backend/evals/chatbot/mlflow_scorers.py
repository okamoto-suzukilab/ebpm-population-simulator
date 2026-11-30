"""MLflow code-based scorers backed by the canonical evaluation metrics."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from evals.chatbot.evaluation_contract import (
    CONTRACT_FLAGS,
    score_answer_quality,
    score_contract_flag,
    score_exact_field,
    score_retrieval_recall,
)


def build_code_scorers() -> list[Any]:
    """Create MLflow scorers lazily so product runtime never imports MLflow."""

    from mlflow.entities import Feedback
    from mlflow.genai.scorers import scorer

    def feedback(name: str, value: bool | float | int | None, rationale: str) -> Feedback:
        return Feedback(name=name, value=value, rationale=rationale)

    @scorer(name="answer_quality")
    def answer_quality(outputs: Mapping[str, Any], expectations: Mapping[str, Any]) -> Feedback:
        value = score_answer_quality(outputs, expectations)
        return feedback("answer_quality", value, "既存の必須語・禁止語・出典・回答拒否条件")

    @scorer(name="retrieval_recall_at_k")
    def retrieval_recall(outputs: Mapping[str, Any], expectations: Mapping[str, Any]) -> Feedback:
        value = score_retrieval_recall(outputs, expectations)
        return feedback("retrieval_recall_at_k", value, "既存datasetの期待sourceに対するRecall@K")

    def exact_scorer(name: str, output_field: str, expectation_field: str) -> Any:
        @scorer(name=name)
        def compare(outputs: Mapping[str, Any], expectations: Mapping[str, Any]) -> Feedback:
            value = score_exact_field(
                outputs,
                expectations,
                output_field=output_field,
                expectation_field=expectation_field,
            )
            rationale = "期待値なしのため対象外" if value is None else "期待値との完全一致"
            return feedback(name, value, rationale)

        return compare

    def flag_scorer(field: str) -> Any:
        @scorer(name=field)
        def check(outputs: Mapping[str, Any]) -> Feedback:
            value = score_contract_flag(outputs, field)
            rationale = "runner metadataなしのため対象外" if value is None else "runnerの決定的contract判定"
            return feedback(field, value, rationale)

        return check

    def numeric_scorer(field: str) -> Any:
        @scorer(name=field)
        def measure(outputs: Mapping[str, Any]) -> Feedback:
            value = outputs.get(field)
            numeric = value if isinstance(value, (int, float)) and not isinstance(value, bool) else None
            rationale = "計測値なし" if numeric is None else "runnerが記録した実測値"
            return feedback(field, numeric, rationale)

        return measure

    scorers = [
        answer_quality,
        retrieval_recall,
        exact_scorer("route_match", "route", "expected_route"),
        exact_scorer("screen_match", "screen", "expected_screen"),
        exact_scorer("capability_match", "capabilities", "expected_capabilities"),
        exact_scorer("answer_mode_match", "answer_mode", "expected_answer_mode"),
    ]
    scorers.extend(flag_scorer(field) for field in CONTRACT_FLAGS)
    scorers.extend(
        numeric_scorer(field)
        for field in (
            "latency_ms",
            "embedding_tokens",
            "input_tokens",
            "output_tokens",
            "total_tokens",
            "estimated_cost_usd",
        )
    )
    return scorers
