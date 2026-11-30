"""Shared fixed fixture for Overview capability and answer evaluation."""

from __future__ import annotations

import json
import argparse
import os
from pathlib import Path
from typing import Any

import pandas as pd

from app.services.analysis_session import session_state_store, use_session
from app.services.chatbot.context import AnalysisSnapshot
from app.services.chatbot.answer import ChatTurn, UiContext, answer
from app.services.chatbot.context import context_version_for_snapshot
from app.services.llm.client import CompletionResult, chat_completion_with_usage
from app.services.llm.model_policy import DEFAULT_MODEL


HERE = Path(__file__).resolve().parent
DEFAULT_CASES = HERE / "overview_cases.json"
FIXED_OVERVIEW_SHEET_NAMES = (
    "人口関係データ", "県外転出状況", "平均値", "人口ピラミッド", "想定される原因",
)


def fixed_overview_dataframe() -> pd.DataFrame:
    return pd.DataFrame({
        "市町村": ["水戸市", "日立市", "つくば市", "土浦市"],
        "人口": [270000, 170000, 250000, 140000],
        "人口増減数": [-1200, -2600, 1500, -700],
        "社会増減数": [300, -900, 2100, 100],
        "自然増減数": [-1500, -1700, -600, -800],
        "転入数": [11000, 5000, 15000, 5200],
        "転出数": [10700, 5900, 12900, 5100],
        "出生数": [1800, 900, 2300, 850],
        "死亡数": [3300, 2600, 2900, 1650],
    })


def fixed_overview_snapshot() -> AnalysisSnapshot:
    return AnalysisSnapshot(
        dataframe=fixed_overview_dataframe(), cause_dataframe=None, pca_result=None,
        pca_components_count=None, pca_labels={}, impact_result=None,
    )


def load_overview_cases(path: Path = DEFAULT_CASES) -> list[dict[str, Any]]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, list) or not all(isinstance(item, dict) for item in payload):
        raise ValueError("Overview evaluation cases must be a JSON list of objects")
    ids = [str(item.get("id") or "") for item in payload]
    if not all(ids) or len(ids) != len(set(ids)):
        raise ValueError("Overview evaluation case IDs must be present and unique")
    if any(item.get("ui_context", {}).get("screen") != "overview" for item in payload):
        raise ValueError("Every Overview evaluation case must use the overview screen")
    return payload


def run_evaluation(cases: list[dict[str, Any]], *, api_key: str, model: str = DEFAULT_MODEL,
                   pricing: dict[str, float] | None = None) -> dict[str, Any]:
    """Run fixed cases through the public answer pipeline and collect scalar metadata."""
    snapshot = fixed_overview_snapshot()
    version = context_version_for_snapshot(snapshot)
    workflows: list[dict[str, Any]] = []
    for case in cases:
        turns: list[ChatTurn] = []
        questions = case.get("turns") or [case["question"]]
        latest = None
        usage: list[CompletionResult] = []

        def tracked_completion(**kwargs: Any) -> str:
            result = chat_completion_with_usage(**kwargs)
            usage.append(result)
            return result.text

        context = case["ui_context"]
        for question in questions:
            latest = answer(
                question=question, history=tuple(turns),
                ui_context=UiContext("overview", context.get("region", "水戸市"),
                                     compare_region=context.get("compare_region")),
                analysis_snapshot=snapshot, api_key=api_key, model=model,
                completion_with_usage=tracked_completion,
                current_version=lambda: version,
                sheet_names_loader=lambda: FIXED_OVERVIEW_SHEET_NAMES,
            )
            turns.extend((ChatTurn("user", question), ChatTurn("assistant", latest.answer)))
        assert latest is not None
        workflows.append({
            "case_id": case["id"], "answer": latest.answer,
            "required_all_passed": all(term in latest.answer for term in case.get("required_all", ())),
            "forbidden_passed": all(term not in latest.answer for term in case.get("forbidden", ())),
            "answer_mode": latest.answer_mode,
            "planner_strategy": latest.trace.planner_strategy,
            "subject_ids": list(latest.trace.subject_ids),
            "evidence_roles": list(latest.trace.evidence_roles),
            "capability_names": list(latest.trace.capability_names),
            "fact_ids": list(latest.trace.fact_ids),
            "fallback_reason": latest.trace.fallback_reason,
            "prompt_tokens": sum(item.prompt_tokens or 0 for item in usage),
            "completion_tokens": sum(item.completion_tokens or 0 for item in usage),
        })
    return {"model": model, "workflows": workflows, "pricing": pricing or {}}


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cases", type=Path, default=DEFAULT_CASES)
    parser.add_argument("--output", type=Path, default=HERE / "reports" / "overview-structured.json")
    parser.add_argument("--model", default=DEFAULT_MODEL)
    return parser


def main(argv: list[str] | None = None) -> int:
    with use_session(session_state_store.create_session()):
        args = build_parser().parse_args(argv)
        api_key = os.environ.get("OPENAI_API_KEY", "")
        if not api_key:
            raise SystemExit("OPENAI_API_KEY is required")
        report = run_evaluation(load_overview_cases(args.cases), api_key=api_key, model=args.model)
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
        print(args.output)
        return 0


if __name__ == "__main__":
    raise SystemExit(main())
