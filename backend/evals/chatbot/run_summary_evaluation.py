"""Evaluate Summary and cross-screen answers against a fixed analysis snapshot."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
from typing import Any

import pandas as pd

from app.services.analysis_session import session_state_store, use_session
from app.services.chatbot.answer import ChatTurn, UiContext, answer
from app.services.chatbot.context import AnalysisSnapshot, context_version_for_snapshot
from app.services.llm.client import CompletionResult, chat_completion_with_usage
from app.services.llm.model_policy import DEFAULT_MODEL

HERE = Path(__file__).resolve().parent
DEFAULT_CASES = HERE / "summary_cases.json"


def fixed_summary_snapshot() -> AnalysisSnapshot:
    return AnalysisSnapshot(
        dataframe=pd.DataFrame({"市町村": ["水戸市", "日立市", "つくば市", "土浦市"], "人口増減率": [-0.1, -0.2, 0.1, -0.05], "住宅": [1.0, 2.0, 3.0, 4.0]}),
        cause_dataframe=pd.DataFrame({"市町村": ["水戸市", "日立市", "つくば市", "土浦市"], "住宅": [1.0, 2.0, 3.0, 4.0]}),
        pca_result={"components": []}, pca_components_count=1, pca_labels={},
        impact_result={"n_components": 1, "targets": {"人口増減率": {
            "adj_r_squared": 0.64, "contributions": {"labels": ["住宅"], "values": [0.4]}}}, "derived_contributions": {"人口増減率": {"labels": ["住宅"], "values": [0.4]}}},
    )


def load_summary_cases(path: Path = DEFAULT_CASES) -> list[dict[str, Any]]:
    cases = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(cases, list) or not all(isinstance(case, dict) for case in cases):
        raise ValueError("Summary cases must be a list of objects")
    ids = [case.get("id") for case in cases]
    if not all(isinstance(identifier, str) and identifier for identifier in ids) or len(ids) != len(set(ids)):
        raise ValueError("Summary case IDs must be present and unique")
    return cases


def case_state(fixture: str | None) -> tuple[AnalysisSnapshot, dict[str, Any] | None]:
    snapshot = fixed_summary_snapshot()
    if fixture == "missing_data":
        snapshot.dataframe = None
    elif fixture == "missing_pca":
        snapshot.pca_result = None
    elif fixture == "missing_impact":
        snapshot.impact_result = None
    simulation = {"context_version": context_version_for_snapshot(snapshot),
                  "region": "水戸市", "target": "人口増減率",
                  "baseline": {"predicted": -0.5, "actual": -0.6}, "after": -0.3,
                  "delta": 0.2, "unit": "%ポイント", "variable_effects": [{"name": "住宅",
                  "mode": "percent", "change_rate": 10.0, "value_before": 1.0,
                  "value_after": 1.1, "target_delta": 0.2}], "pc_effects": []}
    if fixture == "missing_simulation":
        simulation = None
    elif fixture == "simulation_other_region":
        simulation["region"] = "日立市"
    elif fixture == "simulation_stale":
        simulation["context_version"] = "old-version"
    return snapshot, simulation


def run_evaluation(cases: list[dict[str, Any]], *, api_key: str,
                   model: str = DEFAULT_MODEL) -> dict[str, Any]:
    workflows: list[dict[str, Any]] = []
    for case in cases:
        context = case["ui_context"]
        snapshot, simulation = case_state(context.get("fixture"))
        version = context_version_for_snapshot(snapshot)
        history: list[ChatTurn] = []
        usage: list[CompletionResult] = []

        def tracked_completion(**kwargs: Any) -> CompletionResult:
            result = chat_completion_with_usage(**kwargs)
            usage.append(result)
            return result

        for question in case.get("turns") or [case["question"]]:
            result = answer(
                question=question, history=tuple(history),
                ui_context=UiContext("summary", context.get("region"), context.get("target")),
                analysis_snapshot=snapshot, api_key=api_key, model=model,
                completion_with_usage=tracked_completion,
                result_loader=lambda simulation=simulation: simulation,
                current_version=lambda version=version: version,
                cross_screen_from=context.get("source_screen"),
                referenced_screens=tuple(context.get("referenced_screens", ())),
            )
            history.extend((ChatTurn("user", question), ChatTurn("assistant", result.answer)))
        workflows.append({
            "case_id": case["id"],
            "required_all_passed": all(term in result.answer for term in case["required_all"]),
            "forbidden_passed": all(term not in result.answer for term in case["forbidden"]),
            "expected_mode_passed": result.answer_mode == case["expected_answer_mode"],
            "expected_route_passed": result.trace.intent == case["expected_route"],
            "expected_caveats_passed": set(case.get("expected_caveats", ())).issubset(result.caveats),
            "expected_capabilities_passed": set(case["expected_capabilities"]).issubset(result.trace.capability_names),
            "answer_mode": result.answer_mode, "intent": result.trace.intent,
            "capability_names": list(result.trace.capability_names), "fact_ids": list(result.trace.fact_ids),
            "caveats": list(result.caveats), "planner_strategy": result.trace.planner_strategy,
            "fallback_reason": result.trace.fallback_reason,
            "omitted_claim_count": result.omitted_claim_count,
            "cross_screen_from": result.trace.cross_screen_from,
            "referenced_screens": list(result.trace.referenced_screens),
            "prompt_tokens": sum(item.prompt_tokens or 0 for item in usage),
            "completion_tokens": sum(item.completion_tokens or 0 for item in usage),
        })
    return {"model": model, "workflows": workflows}


def main(argv: list[str] | None = None) -> int:
    with use_session(session_state_store.create_session()):
        parser = argparse.ArgumentParser(description=__doc__)
        parser.add_argument("--cases", type=Path, default=DEFAULT_CASES)
        parser.add_argument("--output", type=Path, default=HERE / "reports" / "summary-structured.json")
        parser.add_argument("--model", default=DEFAULT_MODEL)
        args = parser.parse_args(argv)
        api_key = os.environ.get("OPENAI_API_KEY", "")
        if not api_key:
            raise SystemExit("OPENAI_API_KEY is required for Summary evaluation; no report was written")
        report = run_evaluation(load_summary_cases(args.cases), api_key=api_key, model=args.model)
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
        print(args.output)
        return 0


if __name__ == "__main__":
    raise SystemExit(main())
