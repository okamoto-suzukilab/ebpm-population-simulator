"""Pure conversion and scoring helpers for chatbot offline evaluation."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

from app.services.chatbot.router import route_intent
from evals.chatbot.metrics import estimate_cost_usd, evaluate_answer, recall_at_k


CONTRACT_FLAGS = (
    "plan_valid",
    "required_arguments_bound",
    "capability_output_valid",
    "grounding_passed",
)


@dataclass(frozen=True, slots=True)
class EvaluationDataset:
    """MLflow-ready rows plus stable metadata about their source report."""

    rows: tuple[dict[str, Any], ...]
    variant: str
    case_count: int
    dataset_name: str


def _mapping(value: object) -> Mapping[str, Any]:
    return value if isinstance(value, Mapping) else {}


def _string_list(value: object) -> list[str]:
    if not isinstance(value, Sequence) or isinstance(value, (str, bytes)):
        return []
    return [item for item in value if isinstance(item, str)]


def _optional_bool(value: object) -> bool | None:
    return value if isinstance(value, bool) else None


def _normalise_report_output(
    case: Mapping[str, Any],
    result: Mapping[str, Any],
    *,
    pricing: Mapping[str, Any] | None,
) -> dict[str, Any]:
    retrieval = _mapping(result.get("retrieval"))
    answer = _mapping(result.get("answer"))
    workflow = _mapping(result.get("workflow"))
    route = _mapping(result.get("route"))
    tokens = _mapping(answer.get("tokens"))
    ui_context = _mapping(case.get("ui_context"))
    sources = _string_list(retrieval.get("sources"))
    text = answer.get("text") if isinstance(answer.get("text"), str) else ""
    input_tokens = tokens.get("prompt") if isinstance(tokens.get("prompt"), int) else None
    output_tokens = tokens.get("completion") if isinstance(tokens.get("completion"), int) else None

    output: dict[str, Any] = {
        "answer": text,
        "sources": sources,
        "route": route.get("intent") if isinstance(route.get("intent"), str) else None,
        "screen": ui_context.get("screen") if isinstance(ui_context.get("screen"), str) else None,
        "answer_mode": answer.get("answer_mode") if isinstance(answer.get("answer_mode"), str) else None,
        "capabilities": _string_list(workflow.get("capability_names")),
        "latency_ms": answer.get("latency_ms") if isinstance(answer.get("latency_ms"), (int, float)) else None,
        "embedding_tokens": (
            retrieval.get("embedding_tokens")
            if isinstance(retrieval.get("embedding_tokens"), int)
            else None
        ),
        "input_tokens": input_tokens,
        "output_tokens": output_tokens,
        "total_tokens": tokens.get("total") if isinstance(tokens.get("total"), int) else None,
        "estimated_cost_usd": estimate_cost_usd(input_tokens, output_tokens, dict(pricing) if pricing else None),
    }
    for field in CONTRACT_FLAGS:
        output[field] = _optional_bool(workflow.get(field))
    return output


def prepare_mlflow_dataset(
    cases: Sequence[Mapping[str, Any]],
    report: Mapping[str, Any],
    *,
    variant: str,
    pricing: Mapping[str, Any] | None = None,
    dataset_name: str = "backend/evals/chatbot/cases.json",
) -> EvaluationDataset:
    """Join the canonical cases to one runner report without dropping rows."""

    if not isinstance(variant, str) or not variant.strip():
        raise ValueError("variant must be a non-empty string")
    if not isinstance(dataset_name, str) or not dataset_name.strip():
        raise ValueError("dataset_name must be a non-empty string")
    case_ids = [case.get("id") for case in cases]
    if any(not isinstance(case_id, str) or not case_id for case_id in case_ids):
        raise ValueError("every evaluation case must have a non-empty id")
    if len(case_ids) != len(set(case_ids)):
        raise ValueError("evaluation case ids must be unique")

    report_results = report.get("results")
    if not isinstance(report_results, Sequence) or isinstance(report_results, (str, bytes)):
        raise ValueError("evaluation report results must be a list")
    result_by_id: dict[str, Mapping[str, Any]] = {}
    for item in report_results:
        if not isinstance(item, Mapping) or not isinstance(item.get("id"), str):
            raise ValueError("every report result must have a string id")
        case_id = item["id"]
        if case_id in result_by_id:
            raise ValueError(f"duplicate report result id: {case_id}")
        result_by_id[case_id] = item

    missing = sorted(set(case_ids) - set(result_by_id))
    extra = sorted(set(result_by_id) - set(case_ids))
    if missing or extra:
        raise ValueError(f"report/case ids differ: missing={missing}, extra={extra}")

    rows: list[dict[str, Any]] = []
    for case in cases:
        case_id = str(case["id"])
        output = _normalise_report_output(case, result_by_id[case_id], pricing=pricing)
        ui_context = dict(_mapping(case.get("ui_context")))
        expected_route = case.get("expected_route")
        if not isinstance(expected_route, str):
            expected_route = route_intent(case["question"], ui_context.get("screen")).intent
        expected_screen = case.get("expected_screen", ui_context.get("screen"))
        expectations = {
            "required_all": list(case.get("required_all", [])),
            "required_any": list(case.get("required_any", [])),
            "forbidden": list(case.get("forbidden", [])),
            "expect_abstention": bool(case.get("expect_abstention", False)),
            "expected_sources": list(case.get("expected_sources", [])),
            "expected_route": expected_route,
        }
        optional_expectations = {
            "expected_screen": expected_screen,
            "expected_capabilities": case.get("expected_capabilities"),
            "expected_answer_mode": case.get("expected_answer_mode"),
        }
        expectations.update(
            (key, value) for key, value in optional_expectations.items() if value is not None
        )
        rows.append(
            {
                "inputs": {
                    "case_id": case_id,
                    "category": case.get("category"),
                    "question": case["question"],
                    "history": list(case.get("history", [])),
                    "ui_context": ui_context,
                    "variant": variant.strip(),
                },
                "outputs": output,
                "expectations": expectations,
            }
        )
    return EvaluationDataset(tuple(rows), variant.strip(), len(rows), dataset_name.strip())


def score_answer_quality(outputs: Mapping[str, Any], expectations: Mapping[str, Any]) -> bool:
    case = {
        "required_all": expectations.get("required_all", []),
        "required_any": expectations.get("required_any", []),
        "forbidden": expectations.get("forbidden", []),
        "expected_sources": expectations.get("expected_sources", []),
        "expect_abstention": expectations.get("expect_abstention", False),
    }
    result = evaluate_answer(
        str(outputs.get("answer") or ""),
        _string_list(outputs.get("sources")),
        case,
    )
    return bool(result["passed"])


def score_retrieval_recall(outputs: Mapping[str, Any], expectations: Mapping[str, Any]) -> float | None:
    return recall_at_k(
        _string_list(expectations.get("expected_sources")),
        _string_list(outputs.get("sources")),
    )


def score_exact_field(
    outputs: Mapping[str, Any],
    expectations: Mapping[str, Any],
    *,
    output_field: str,
    expectation_field: str,
) -> bool | None:
    expected = expectations.get(expectation_field)
    actual = outputs.get(output_field)
    if expected is None:
        return None
    if isinstance(expected, Sequence) and not isinstance(expected, (str, bytes)):
        return tuple(_string_list(actual)) == tuple(_string_list(expected))
    return actual == expected


def score_contract_flag(outputs: Mapping[str, Any], field: str) -> bool | None:
    value = outputs.get(field)
    return value if isinstance(value, bool) else None
