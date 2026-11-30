from __future__ import annotations

from collections.abc import Iterable
import math


def _unique(values: Iterable[str]) -> list[str]:
    return list(dict.fromkeys(values))


def recall_at_k(expected_sources: Iterable[str], retrieved_sources: Iterable[str]) -> float | None:
    """Return source-level recall, or None when retrieval is not applicable."""
    expected = set(expected_sources)
    if not expected:
        return None
    retrieved = set(retrieved_sources)
    return len(expected & retrieved) / len(expected)


def reciprocal_rank(expected_sources: Iterable[str], retrieved_sources: Iterable[str]) -> float | None:
    """Return the reciprocal rank of the first expected source."""
    expected = set(expected_sources)
    if not expected:
        return None
    for rank, source in enumerate(_unique(retrieved_sources), start=1):
        if source in expected:
            return 1.0 / rank
    return 0.0


def evaluate_answer(answer: str, sources: Iterable[str], case: dict) -> dict:
    """Run deterministic, explainable checks against a generated answer."""
    required_all = case.get("required_all", [])
    required_any = case.get("required_any", [])
    forbidden = case.get("forbidden", [])
    expected_sources = set(case.get("expected_sources", []))
    actual_sources = set(sources)

    checks = {
        "required_all": all(term in answer for term in required_all),
        "required_any": not required_any or any(term in answer for term in required_any),
        "forbidden": not any(term in answer for term in forbidden),
        "source": not expected_sources or bool(expected_sources & actual_sources),
    }
    if case.get("expect_abstention"):
        checks["abstention"] = "資料に記載がありません" in answer

    return {"passed": all(checks.values()), "checks": checks}


def mean_applicable(values: Iterable[float | None]) -> float | None:
    applicable = [value for value in values if value is not None]
    return sum(applicable) / len(applicable) if applicable else None


def percentile(values: Iterable[float | int | None], percentile_rank: float) -> float | None:
    """Return a linearly interpolated percentile, ignoring missing values."""
    if not 0 <= percentile_rank <= 100:
        raise ValueError("percentile_rank must be between 0 and 100")
    ordered = sorted(float(value) for value in values if value is not None)
    if not ordered:
        return None
    position = (len(ordered) - 1) * percentile_rank / 100
    lower = math.floor(position)
    upper = math.ceil(position)
    if lower == upper:
        return ordered[lower]
    return ordered[lower] + (ordered[upper] - ordered[lower]) * (position - lower)


def estimate_cost_usd(
    input_tokens: int | None,
    output_tokens: int | None,
    pricing: dict | None,
) -> float | None:
    """Estimate cost from caller-supplied USD-per-million-token settings."""
    if not pricing or input_tokens is None or output_tokens is None:
        return None
    input_rate = pricing.get("input_usd_per_million_tokens")
    output_rate = pricing.get("output_usd_per_million_tokens")
    if not isinstance(input_rate, (int, float)) or not isinstance(output_rate, (int, float)):
        return None
    if input_rate < 0 or output_rate < 0:
        raise ValueError("pricing rates must not be negative")
    return round((input_tokens * input_rate + output_tokens * output_rate) / 1_000_000, 8)


def summarize_answer_runs(results: Iterable[dict], pricing: dict | None = None) -> dict:
    """Aggregate comparable quality, latency, token, and configured-cost data."""
    answers = [item["answer"] for item in results if "answer" in item]
    input_tokens = sum((item.get("tokens", {}).get("prompt") or 0) for item in answers)
    output_tokens = sum((item.get("tokens", {}).get("completion") or 0) for item in answers)
    total_tokens = sum((item.get("tokens", {}).get("total") or 0) for item in answers)
    latencies = [item.get("latency_ms") for item in answers]
    return {
        "quality_pass_rate": mean_applicable(
            1.0 if item.get("evaluation", {}).get("passed") else 0.0 for item in answers
        ),
        "latency_ms": {
            "mean": mean_applicable(latencies),
            "p50": percentile(latencies, 50),
            "p95": percentile(latencies, 95),
        },
        "tokens": {"input": input_tokens, "output": output_tokens, "total": total_tokens},
        "estimated_cost_usd": estimate_cost_usd(input_tokens, output_tokens, pricing),
        "pricing_configured": pricing is not None,
    }
