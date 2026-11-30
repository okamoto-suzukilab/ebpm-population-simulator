from __future__ import annotations

import unittest
import json
import math
import hashlib
from collections import Counter
from pathlib import Path

from evals.chatbot.cross_screen.schema import CATEGORIES, SCREENS, load_cases, validate_cases
from evals.chatbot.cross_screen.build_expected_values import build_values
from app.services.chatbot.planner.capabilities import DEFAULT_CAPABILITY_REGISTRY

HERE = Path(__file__).resolve().parents[2] / "evals" / "chatbot" / "cross_screen"


def complete_cases():
    return [
        {
            "id": f"{screen}-{category}",
            "screen": screen,
            "category": category,
            "question": "この画面について教えてください。",
            "ui_context": {"screen": screen},
            "expected_points": ["根拠に沿って答える"],
            "expected_evidence": [],
            "expected_values": [],
            "fixture": "none",
        }
        for screen in SCREENS for category in CATEGORIES
    ]


class CrossScreenCasesSchemaTest(unittest.TestCase):
    def test_approved_112_cases_are_unchanged(self) -> None:
        approved = load_cases(HERE / "cases.json")[:112]
        digest = hashlib.sha256(
            json.dumps(approved, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode("utf-8")
        ).hexdigest()
        self.assertEqual(digest, "9d1c6243d95707d5bed267db06b8be8a4078d30bd0960bf43acf6e4b0280fd65")

    def test_new_100_case_mix_and_evidence(self) -> None:
        cases = load_cases(HERE / "cases.json")
        self.assertEqual(len(cases), 212)
        added = cases[112:]
        digest = hashlib.sha256(
            json.dumps(added, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode("utf-8")
        ).hexdigest()
        self.assertEqual(digest, "ea3ec332624367b938002f294aba70e40c5a944295ebe96ddc5943f4215451a5")
        self.assertEqual(Counter(case["category"] for case in added), {
            "how_to": 49, "general": 35, "analysis": 16,
        })
        self.assertEqual(len({case["question"] for case in cases}), 212)
        manual_files = {path.name for path in (HERE.parents[2] / "knowledge").glob("*.md")}
        valid_evidence = manual_files | set(DEFAULT_CAPABILITY_REGISTRY.names())
        for case in added:
            self.assertTrue(set(case["expected_evidence"]) <= valid_evidence, case["id"])

    def test_expected_values_match_product_analysis(self) -> None:
        workbook = HERE / "fixture" / "読み込みデータ_最新版.xlsx"
        with (HERE / "expected_values.json").open(encoding="utf-8") as handle:
            saved = json.load(handle)
        calculated = build_values(workbook)
        self.assertEqual(set(saved), set(calculated))
        for key, value in calculated.items():
            with self.subTest(key=key):
                self.assertTrue(math.isclose(saved[key], value, rel_tol=1e-9, abs_tol=1e-10))

    def test_unregistered_workbook_is_rejected_before_reading(self) -> None:
        with self.assertRaisesRegex(ValueError, "registered fixture"):
            build_values(Path(__file__))

    def test_checked_in_evaluation_set_when_available(self) -> None:
        cases_path = HERE / "cases.json"
        values_path = HERE / "expected_values.json"
        self.assertTrue(cases_path.exists())
        self.assertTrue(values_path.exists())
        with values_path.open(encoding="utf-8") as handle:
            expected_values = json.load(handle)
        validate_cases(load_cases(cases_path), expected_values)

    def test_complete_matrix_is_valid(self) -> None:
        validate_cases(complete_cases(), {})

    def test_missing_combination_is_rejected(self) -> None:
        with self.assertRaisesRegex(ValueError, "uncovered"):
            validate_cases(complete_cases()[1:], {})

    def test_duplicate_id_is_rejected(self) -> None:
        cases = complete_cases()
        cases[1]["id"] = cases[0]["id"]
        with self.assertRaisesRegex(ValueError, "duplicate"):
            validate_cases(cases, {})

    def test_non_object_case_is_rejected(self) -> None:
        cases = complete_cases()
        cases[0] = None
        with self.assertRaisesRegex(ValueError, "must be an object"):
            validate_cases(cases, {})

    def test_missing_expected_value_is_rejected(self) -> None:
        cases = complete_cases()
        cases[0]["expected_values"] = ["missing"]
        with self.assertRaisesRegex(ValueError, "unknown expected value"):
            validate_cases(cases, {})

    def test_undefined_fixture_is_rejected(self) -> None:
        cases = complete_cases()
        cases[0]["fixture"] = "future"
        with self.assertRaisesRegex(ValueError, "invalid screen"):
            validate_cases(cases, {})


def test_candidate_block_cases_are_valid():
    from app.services.chatbot.agent.candidate_blocks import normalize_candidate_blocks
    from evals.chatbot.cross_screen.preflight import CANDIDATE_BLOCK_CASES_PATH, load_verified_cases

    cases = load_verified_cases(cases_path=CANDIDATE_BLOCK_CASES_PATH)
    assert len(cases) == 13
    digest = hashlib.sha256(
        json.dumps(cases, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode("utf-8")
    ).hexdigest()
    assert digest == "de8861182dd50f9303f27ae9487cbff8b4d273ca91d54897dbae47b8c2d3adda"
    valid_evidence = set(DEFAULT_CAPABILITY_REGISTRY.names()) | {
        path.name for path in (HERE.parents[2] / "knowledge").glob("*.md")}
    for case in cases:
        blocks = case["ui_context"].get("candidate_blocks", [])
        assert blocks == normalize_candidate_blocks(blocks)
        assert set(case["expected_evidence"]) <= valid_evidence


def test_data_coverage_cases_are_valid():
    from app.services.chatbot.agent.candidate_blocks import normalize_candidate_blocks
    from evals.chatbot.cross_screen.preflight import DATA_COVERAGE_CASES_PATH, load_verified_cases

    cases = load_verified_cases(cases_path=DATA_COVERAGE_CASES_PATH)
    assert len(cases) == 7
    digest = hashlib.sha256(
        json.dumps(cases, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode("utf-8")
    ).hexdigest()
    assert digest == "b517b01ecd7df69564351caa7878553c92c0d1be07869bbb328516ad2f15aae8"
    capability_names = set(DEFAULT_CAPABILITY_REGISTRY.names())
    for case in cases:
        blocks = case["ui_context"].get("candidate_blocks", [])
        assert blocks == normalize_candidate_blocks(blocks)
        assert set(case["expected_evidence"]) <= capability_names

def test_data_coverage_impact_cases_are_valid():
    from app.services.chatbot.agent.candidate_blocks import normalize_candidate_blocks
    from evals.chatbot.cross_screen.preflight import DATA_COVERAGE_IMPACT_CASES_PATH, load_verified_cases

    cases = load_verified_cases(cases_path=DATA_COVERAGE_IMPACT_CASES_PATH)
    assert len(cases) == 7
    digest = hashlib.sha256(
        json.dumps(cases, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode("utf-8")
    ).hexdigest()
    assert digest == "21dd47eb37c2ecf219598fb478cde6f977ccc3e2e8fafdadc6bdefb7ecacfb81"
    capability_names = set(DEFAULT_CAPABILITY_REGISTRY.names())
    for case in cases:
        blocks = case["ui_context"].get("candidate_blocks", [])
        assert blocks == normalize_candidate_blocks(blocks)
        assert set(case["expected_evidence"]) <= capability_names


def test_data_coverage_overview_panels_cases_are_valid():
    from app.services.chatbot.agent.candidate_blocks import normalize_candidate_blocks
    from evals.chatbot.cross_screen.preflight import (
        DATA_COVERAGE_OVERVIEW_PANELS_CASES_PATH,
        load_verified_cases,
    )

    cases = load_verified_cases(cases_path=DATA_COVERAGE_OVERVIEW_PANELS_CASES_PATH)
    assert len(cases) == 7
    digest = hashlib.sha256(
        json.dumps(cases, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode("utf-8")
    ).hexdigest()
    assert digest == "299333d5a857f8f261f360b458b3bc984f4a89a57f81d7859155624f70bfec32"
    capability_names = set(DEFAULT_CAPABILITY_REGISTRY.names())
    for case in cases:
        blocks = case["ui_context"].get("candidate_blocks", [])
        assert blocks == normalize_candidate_blocks(blocks)
        assert set(case["expected_evidence"]) <= capability_names

def test_partial_case_validation_still_rejects_invalid_expected_values():
    cases = complete_cases()[:1]
    cases[0]["expected_values"] = ["missing"]
    with unittest.TestCase().assertRaisesRegex(ValueError, "unknown expected value"):
        validate_cases(cases, {}, requires_full_coverage=False)
