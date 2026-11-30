"""Safety checks shared by cross-screen baseline and comparison runners."""

from __future__ import annotations

import json
import hashlib
from pathlib import Path

from evals.chatbot.cross_screen.schema import load_cases, validate_cases


HERE = Path(__file__).resolve().parent
CASES_PATH = HERE / "cases.json"
CANDIDATE_BLOCK_CASES_PATH = HERE / "candidate_block_cases.json"
DATA_COVERAGE_IMPACT_CASES_PATH = HERE / "data_coverage_impact_cases.json"
DATA_COVERAGE_CASES_PATH = HERE / "data_coverage_cases.json"
DATA_COVERAGE_OVERVIEW_PANELS_CASES_PATH = HERE / "data_coverage_overview_panels_cases.json"


def load_verified_cases(source_path: Path = HERE / "fixture" / "SOURCE.md",
                        cases_path: Path = CASES_PATH) -> list[dict]:
    """Load cases only after a reviewer has recorded the fixture provenance."""
    source = source_path.read_text(encoding="utf-8")
    required = (
        "- 公開統計確認: 済", "- 評価ファイル公開許可: データ作成者", "- 元データURL: https://",
    )
    if not all(item in source for item in required):
        raise ValueError("fixture provenance and publication authorization are not verified")
    workbook = HERE / "fixture" / "読み込みデータ_最新版.xlsx"
    digest = hashlib.sha256(workbook.read_bytes()).hexdigest()
    if f"- 評価ファイルSHA-256: {digest}" not in source:
        raise ValueError("fixture checksum differs from the reviewed provenance")
    source_sheet = HERE / "fixture" / "説明変数_出典整理.xlsx"
    source_digest = hashlib.sha256(source_sheet.read_bytes()).hexdigest()
    if f"- 出典整理ファイルSHA-256: {source_digest}" not in source:
        raise ValueError("source sheet checksum differs from the reviewed provenance")
    with (HERE / "expected_values.json").open(encoding="utf-8") as handle:
        values = json.load(handle)
    cases = load_cases(cases_path)
    validate_cases(cases, values, requires_full_coverage=cases_path.resolve() == CASES_PATH)
    return cases


def validated_pricing(path: Path, *models: str) -> dict:
    with path.open(encoding="utf-8") as handle:
        pricing = json.load(handle)
    for model in models:
        rates = pricing.get(model, {})
        if not all(isinstance(rates.get(key), (float, int)) and not isinstance(rates[key], bool)
                   and rates[key] >= 0 for key in (
                       "input_usd_per_million_tokens", "output_usd_per_million_tokens"
                   )):
            raise ValueError(f"valid pricing required for {model}")
    return pricing
