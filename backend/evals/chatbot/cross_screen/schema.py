"""Validate the human-reviewed cross-screen evaluation set."""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from pathlib import Path

SCREENS = frozenset({"home", "overview", "pca", "impact", "twodmap", "simulation", "summary"})
CATEGORIES = frozenset({"analysis", "general", "how_to", "out_of_scope"})
FIXTURE_STAGES = frozenset({"none", "data", "pca", "impact", "simulation"})
REQUIRED_FIELDS = frozenset({
    "id", "screen", "category", "question", "ui_context", "expected_points",
    "expected_evidence", "expected_values", "fixture",
})
EXPECTED_ACTIONS = frozenset({"answer", "clarify", "withhold", "decline"})
CHANGE_KINDS = frozenset({"維持", "修正", "新規"})
EVALUATION_SETS = frozenset({"daily", "regression", "release"})
SEVERITIES = frozenset({"高", "中", "低"})
EVIDENCE_REQUIREMENTS = frozenset({f"screen:{screen}" for screen in SCREENS} | {"analysis_state"})


def load_cases(path: Path) -> list[dict]:
    with path.open(encoding="utf-8") as handle:
        cases = json.load(handle)
    if not isinstance(cases, list):
        raise ValueError("cases.json must be an array")
    return cases


def validate_cases(cases: Sequence[Mapping], expected_values: Mapping[str, object], *,
                   requires_full_coverage: bool = True) -> None:
    """Raise on malformed data, including missing screen/category coverage."""
    ids: set[str] = set()
    coverage: set[tuple[str, str]] = set()
    for index, case in enumerate(cases):
        if not isinstance(case, Mapping):
            raise ValueError(f"case {index}: must be an object")
        missing = REQUIRED_FIELDS - set(case)
        if missing:
            raise ValueError(f"case {index}: missing {sorted(missing)}")
        case_id = case["id"]
        if not isinstance(case_id, str) or not case_id.strip() or case_id in ids:
            raise ValueError(f"case {index}: invalid or duplicate id")
        ids.add(case_id)
        screen, category, fixture = case["screen"], case["category"], case["fixture"]
        if screen not in SCREENS or category not in CATEGORIES or fixture not in FIXTURE_STAGES:
            raise ValueError(f"case {case_id}: invalid screen, category or fixture")
        coverage.add((screen, category))
        if not isinstance(case["question"], str) or not case["question"].strip():
            raise ValueError(f"case {case_id}: empty question")
        if not isinstance(case["ui_context"], dict) or case["ui_context"].get("screen") != screen:
            raise ValueError(f"case {case_id}: ui_context.screen mismatch")
        if type(case["ui_context"].get("candidate_blocks_tied", False)) is not bool:
            raise ValueError(f"case {case_id}: invalid candidate_blocks_tied")
        if "history" in case and (
            not isinstance(case["history"], list)
            or any(not isinstance(item, dict) or item.get("role") not in {"user", "assistant"}
                   or not isinstance(item.get("content"), str) for item in case["history"])
        ):
            raise ValueError(f"case {case_id}: invalid history")
        for field in ("expected_points", "expected_evidence", "expected_values"):
            items = case[field]
            if not isinstance(items, list) or any(
                not isinstance(item, str) or not item.strip() for item in items
            ):
                raise ValueError(f"case {case_id}: invalid {field}")
        if "schema_version" in case:
            _validate_v2_fields(case)
        if not case["expected_points"]:
            raise ValueError(f"case {case_id}: expected_points is empty")
        for reference in case["expected_values"]:
            if reference not in expected_values:
                raise ValueError(f"case {case_id}: unknown expected value {reference}")
    if not requires_full_coverage:
        return
    uncovered = {(screen, category) for screen in SCREENS for category in CATEGORIES} - coverage
    if uncovered:
        raise ValueError(f"uncovered screen/category combinations: {sorted(uncovered)}")


def _is_string_list(items: object, *, nonempty_items: bool = False) -> bool:
    return isinstance(items, list) and all(
        isinstance(item, str) and (not nonempty_items or item.strip()) for item in items
    )


def _validate_v2_fields(case: Mapping) -> None:
    """Check the v2 fields that are present; v1 cases have no ``schema_version`` key.

    Every v2 field is optional (#187). The scorers fall back to defaults for
    omitted fields: ``expected_action`` "answer", ``forbidden`` and
    ``required_evidence`` empty, ``sets`` ["release"] (a written ``sets``
    must contain "release", so an omitted one defaults to it).
    ``source_ids``, ``change``, ``change_reason`` and ``severity`` are
    record-keeping metadata and are validated only when present.
    """
    case_id = case["id"]
    if type(case["schema_version"]) is not int or case["schema_version"] != 2:
        raise ValueError(f"case {case_id}: unsupported schema_version")
    if "expected_action" in case and case["expected_action"] not in EXPECTED_ACTIONS:
        raise ValueError(f"case {case_id}: invalid expected_action")
    if "forbidden" in case and not _is_string_list(case["forbidden"], nonempty_items=True):
        raise ValueError(f"case {case_id}: invalid forbidden")
    if "required_evidence" in case:
        required = case["required_evidence"]
        if not _is_string_list(required) or any(
            item not in EVIDENCE_REQUIREMENTS for item in required
        ):
            raise ValueError(f"case {case_id}: invalid required_evidence")
    if "source_ids" in case and not _is_string_list(case["source_ids"]):
        raise ValueError(f"case {case_id}: invalid source_ids")
    if "change" in case and case["change"] not in CHANGE_KINDS:
        raise ValueError(f"case {case_id}: invalid change")
    if "change_reason" in case:
        reason = case["change_reason"]
        if not isinstance(reason, str) or (
            case.get("change", "維持") != "維持" and not reason.strip()
        ):
            raise ValueError(f"case {case_id}: invalid change_reason")
    if "sets" in case:
        sets = case["sets"]
        if not _is_string_list(sets) or any(item not in EVALUATION_SETS for item in sets) \
                or "release" not in sets:
            raise ValueError(f"case {case_id}: invalid sets")
    if "severity" in case and case["severity"] not in SEVERITIES:
        raise ValueError(f"case {case_id}: invalid severity")
