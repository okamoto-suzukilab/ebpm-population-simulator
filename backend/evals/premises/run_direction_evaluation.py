"""Judge whether AI explanations and chat answers respect each variable's desirable direction (Issue #139)."""

from __future__ import annotations

import argparse
import json
import os
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

from app.services.analysis_session import session_state_store, use_session
from app.services.llmops.governance import (
    JUDGE_COST_METRIC,
    JUDGE_ENABLED_TAG,
    GovernanceSettings,
    require_judge_budget,
)
from evals.chatbot.cross_screen.fixture_state import FixtureState
from evals.chatbot.cross_screen.judge import DEEPSEEK_MODEL, JudgeCache, judge_points
from evals.chatbot.cross_screen.preflight import validated_pricing
from evals.chatbot.metrics import estimate_cost_usd

TOKYO = ZoneInfo("Asia/Tokyo")
HERE = Path(__file__).resolve().parent
BACKEND_DIR = HERE.parents[1]
CASES_PATH = HERE / "direction_cases.json"
REPORTS = BACKEND_DIR / "evals" / "chatbot" / "reports"
SURFACES = (
    "overview_explanation",
    "impact_gap_explanation",
    "impact_contribution_explanation",
    "summary_explanation",
    "chat",
)
FIXTURE_STAGES = ("data", "impact")
# Upper-bound tokens of one judge call, used only to reserve the judge budget up front.
PROJECTED_JUDGE_INPUT_TOKENS = 5000
PROJECTED_JUDGE_OUTPUT_TOKENS = 1000


def load_direction_cases(path: Path = CASES_PATH) -> list[dict]:
    with path.open(encoding="utf-8") as handle:
        return json.load(handle)


def validate_direction_cases(cases: list[dict]) -> None:
    if not isinstance(cases, list) or not cases:
        raise ValueError("direction cases must be a non-empty list")
    seen_ids: set[str] = set()
    for case in cases:
        case_id = case.get("id") if isinstance(case, dict) else None
        if not isinstance(case_id, str) or not case_id:
            raise ValueError(f"case id must be a non-empty string: {case!r}")
        if case_id in seen_ids:
            raise ValueError(f"duplicate case id: {case_id}")
        seen_ids.add(case_id)
        if case.get("surface") not in SURFACES:
            raise ValueError(f"{case_id}: unknown surface {case.get('surface')!r}")
        if case.get("fixture") not in FIXTURE_STAGES:
            raise ValueError(f"{case_id}: unknown fixture stage {case.get('fixture')!r}")
        region = case.get("region")
        if region is not None and (not isinstance(region, str) or not region):
            raise ValueError(f"{case_id}: region must be a non-empty string or null")
        if case["surface"] != "impact_contribution_explanation" and region is None:
            raise ValueError(f"{case_id}: region is required for {case['surface']}")
        if not isinstance(case.get("question"), str) or not case["question"]:
            raise ValueError(f"{case_id}: question must be a non-empty string")
        points = case.get("expected_points")
        if not isinstance(points, list) or not points or not all(
            isinstance(point, str) and point for point in points
        ):
            raise ValueError(f"{case_id}: expected_points must be a non-empty list of strings")
        if case["surface"] == "chat":
            _validate_chat_case(case_id, case)


def _validate_chat_case(case_id: str, case: dict) -> None:
    ui_context = case.get("ui_context")
    if not isinstance(ui_context, dict) or not isinstance(ui_context.get("screen"), str):
        raise ValueError(f"{case_id}: ui_context must be an object with a screen")
    history = case.get("history", [])
    if not isinstance(history, list) or not all(
        isinstance(turn, dict)
        and turn.get("role") in {"user", "assistant"}
        and isinstance(turn.get("content"), str)
        and turn["content"]
        for turn in history
    ):
        raise ValueError(f"{case_id}: history must be a list of user/assistant turns with content")


def produce_answer(case: dict, *, api_key: str, model: str) -> str:
    # Call the route functions so the answer goes through the same preprocessing as the screen.
    # HTTPException is not caught: a broken setup must stop the run, not count as a failed case.
    surface = case["surface"]
    if surface == "overview_explanation":
        from app.api.routes.overview import explain_overview

        return explain_overview({"api_key": api_key, "region": case["region"], "model": model})["explanation"]
    if surface == "impact_gap_explanation":
        from app.api.routes.impact import GapExplainRequest, explain_impact_gap

        request = GapExplainRequest(api_key=api_key, region=case["region"], model=model)
        return explain_impact_gap(request)["explanation"]
    if surface == "impact_contribution_explanation":
        from app.api.routes.impact import ContributionExplainRequest, explain_impact_contributions

        request = ContributionExplainRequest(api_key=api_key, model=model)
        return explain_impact_contributions(request)["explanation_a"]
    if surface == "summary_explanation":
        from app.api.routes.overview import explain_overview
        from app.api.routes.summary import SummaryRequest, explain_summary

        # On the screen the summary is built from the overview explanation of the same region.
        overview = explain_overview({"api_key": api_key, "region": case["region"], "model": model})
        request = SummaryRequest(
            api_key=api_key, region=case["region"], overview_text=overview["explanation"], model=model
        )
        return explain_summary(request)["explanation"]
    if surface == "chat":
        # The agent always uses DEFAULT_MODEL, so --model does not apply to chat cases.
        from app.services.chatbot.agent.runner import answer_with_agent

        return answer_with_agent(
            api_key=api_key, message=case["question"],
            history=case.get("history"), ui_context=case["ui_context"],
        )["answer"]
    raise ValueError(f"unknown surface: {surface}")


def judge_trials(case: dict, answers: list[str], *, deepseek_key: str, cache: JudgeCache) -> list[dict]:
    rows = []
    for trial, answer in enumerate(answers, start=1):
        judgement = judge_points(case, answer, [], api_key=deepseek_key, cache=cache)
        rows.append({
            "id": case["id"],
            "trial": trial,
            "answer": answer,
            "points_met": judgement["points_met"],
            "reason": judgement["reason"],
            "passed": all(judgement["points_met"]),
            "judge_input_tokens": 0 if judgement["cached"] else judgement["input_tokens"],
            "judge_output_tokens": 0 if judgement["cached"] else judgement["output_tokens"],
        })
    return rows


def run(
    cases: list[dict],
    *,
    openai_key: str,
    deepseek_key: str,
    model: str,
    trials: int,
    cache: JudgeCache,
) -> dict:
    with use_session(session_state_store.create_session()):
        fixture = FixtureState.load()
    rows: list[dict] = []
    passed_case_ids: list[str] = []
    failed_case_ids: list[str] = []
    for case in cases:
        answers = []
        for _ in range(trials):
            # A fresh session per trial keeps state from leaking between trials.
            with use_session(session_state_store.create_session()):
                fixture.apply(case["fixture"])
                answers.append(produce_answer(case, api_key=openai_key, model=model))
        case_rows = judge_trials(case, answers, deepseek_key=deepseek_key, cache=cache)
        rows.extend(case_rows)
        passed_trials = sum(row["passed"] for row in case_rows)
        (passed_case_ids if passed_trials * 2 > trials else failed_case_ids).append(case["id"])
    return {
        "configuration": {"model": model, "trials": trials, "case_count": len(cases)},
        "rows": rows,
        "summary": {
            "passed_case_ids": passed_case_ids,
            "failed_case_ids": failed_case_ids,
            "all_passed": not failed_case_ids,
        },
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--surface", action="append", choices=SURFACES)
    parser.add_argument("--trials", type=int, default=3)
    parser.add_argument("--model", choices=["gpt-4o-mini", "gpt-4.1-mini"], default="gpt-4o-mini")
    parser.add_argument("--pricing-config", type=Path, required=True)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    if args.trials <= 0 or args.trials % 2 != 1:
        parser.error("--trials must be a positive odd number")

    cases = load_direction_cases()
    validate_direction_cases(cases)
    if args.surface:
        cases = [case for case in cases if case["surface"] in args.surface]
    if not cases:
        # Zero cases would report all_passed and exit 0 without judging anything.
        parser.error("no direction cases match --surface")
    pricing = validated_pricing(args.pricing_config, args.model, DEEPSEEK_MODEL)
    judge_pricing = pricing[DEEPSEEK_MODEL]
    projected = len(cases) * args.trials * estimate_cost_usd(
        PROJECTED_JUDGE_INPUT_TOKENS, PROJECTED_JUDGE_OUTPUT_TOKENS, judge_pricing
    )
    print(json.dumps({"case_count": len(cases), "trials": args.trials,
                      "projected_judge_cost_usd": projected}, ensure_ascii=False))
    if args.dry_run:
        return 0

    from dotenv import load_dotenv

    load_dotenv(BACKEND_DIR / ".env")
    openai_key = os.environ.get("OPENAI_API_KEY")
    deepseek_key = os.environ.get("EVAL_DEEPSEEK_API_KEY")
    if not openai_key or not deepseek_key:
        parser.error("OPENAI_API_KEY and EVAL_DEEPSEEK_API_KEY are required")
    settings = GovernanceSettings.from_environment()
    import mlflow

    mlflow.set_tracking_uri(settings.tracking_uri)
    mlflow.set_experiment(settings.experiment_name)
    require_judge_budget(settings=settings, projected_cost_usd=projected)
    output = args.output or REPORTS / f"premises-direction-{datetime.now(TOKYO):%Y%m%d-%H%M%S}.json"
    cache = JudgeCache(REPORTS / "premises-direction-judge-cache.json")
    with mlflow.start_run(tags={JUDGE_ENABLED_TAG: "true", "evaluation": "premises-direction"}):
        # Reserve the projected cost first so the shared monthly budget sees this run while it is in progress.
        mlflow.log_metric(JUDGE_COST_METRIC, projected)
        report = run(cases, openai_key=openai_key, deepseek_key=deepseek_key, model=args.model,
                     trials=args.trials, cache=cache)
        actual_judge_cost = sum(
            estimate_cost_usd(row["judge_input_tokens"], row["judge_output_tokens"], judge_pricing)
            for row in report["rows"]
        )
        mlflow.log_metric(JUDGE_COST_METRIC, actual_judge_cost)
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
        mlflow.log_artifact(str(output))

    summary = report["summary"]
    print(json.dumps(summary, ensure_ascii=False))
    print(f"saved: {output}")
    return 0 if summary["all_passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
