"""Run a serial, evidence-captured legacy chatbot baseline on approved cases."""

from __future__ import annotations

import argparse
import asyncio
import hashlib
import json
import os
import time
from collections.abc import Callable
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

from app.services.analysis_session import session_state_store, use_session
from app.services.chatbot.chat import generate_chat_answer
from app.services.llm.errors import LLMServiceError
from app.services.llmops.governance import (
    JUDGE_COST_METRIC,
    JUDGE_ENABLED_TAG,
    GovernanceSettings,
    require_judge_budget,
)
from dotenv import load_dotenv

from evals.chatbot.cross_screen.capture import capture_agent_evidence, capture_legacy_evidence, capture_openai_usage
from evals.chatbot.cross_screen.fixture_state import FixtureState
from evals.chatbot.cross_screen.judge import (
    DEEPSEEK_MODEL, JudgeCache, judge_case_v2, judge_points, ragas_scores,
)
from evals.chatbot.cross_screen.preflight import CASES_PATH, HERE, load_verified_cases, validated_pricing
from evals.chatbot.cross_screen.scorers import (
    REFUSAL_ACTIONS, category_rates, error_trial_v2, evidence_accuracy, majority_by_case,
    score_trial_v2, summarize_v2,
)
from evals.chatbot.metrics import estimate_cost_usd, percentile
from evals.chatbot.numeric_grounding import unsupported_numbers

TOKYO = ZoneInfo("Asia/Tokyo")
FAILURE_METRIC_NAMES = {
    "誤った拒否": "false_refusal", "範囲外への回答": "answered_out_of_scope",
    "行動の誤り": "wrong_action", "禁止事項": "forbidden", "数値・対象の誤り": "values_or_target",
    "根拠のない主張": "ungrounded", "内容の誤り": "content",
    "手順違反（内容は正しい）": "evidence_procedure", "製品エラー": "product_error",
}
DIMENSION_LABELS = {
    "s1_content": "S1 内容", "s2_values": "S2 数値・単位・対象", "s3_grounding": "S3 根拠との整合",
    "s4_evidence": "S4 必須の根拠取得", "s5_action": "S5 行動の選択", "s6_forbidden": "S6 禁止事項",
}


def is_v2_case(case: dict) -> bool:
    return case.get("schema_version") == 2


def v2_metrics(summary: dict) -> dict[str, float]:
    """MLflow metric names for the v2 block; dimensions without scored trials are skipped."""
    metrics = {f"cross_screen.v2.{dimension}_rate": rate
               for dimension, rate in summary["dimension_rates"].items() if rate is not None}
    if summary["false_refusal_rate"] is not None:
        metrics["cross_screen.v2.false_refusal_rate"] = summary["false_refusal_rate"]
    metrics.update({f"cross_screen.v2.failure.{FAILURE_METRIC_NAMES[label]}": count
                    for label, count in summary["failure_counts"].items()})
    return metrics
REPORTS = HERE.parent / "reports"


def projected_judge_cost(case_count: int, trials: int, pricing: dict,
                         *, input_tokens: int = 5000, output_tokens: int = 1000) -> float:
    """Conservative per-answer reservation; actual costs are recorded separately."""
    per_answer = estimate_cost_usd(input_tokens, output_tokens, pricing[DEEPSEEK_MODEL])
    return round(case_count * trials * 4 * per_answer, 8)  # point judge + Ragas calls


def priced_usage(record: dict, pricing: dict) -> float:
    input_tokens, output_tokens = record["input_tokens"], record["output_tokens"]
    if not isinstance(input_tokens, int) or not isinstance(output_tokens, int):
        raise ValueError("API usage is missing token counts")  # noqa: TRY004 - preserve evaluation API contract
    cost = estimate_cost_usd(input_tokens, output_tokens, pricing[record["model"]])
    if cost is None:
        raise ValueError("API usage could not be priced")
    return cost


def markdown_report(report: dict) -> str:
    summary = report["summary"]
    lines = [
        "# 横断チャット評価結果",
        "",
        f"- 方式: {report['configuration']['variant']}",
        f"- モデル: {report['configuration']['model']}",
        f"- ケース数: {len({row['id'] for row in report['rows']})}",
        f"- 試行数: {report['configuration']['trials']}",
        f"- 多数決による全体正答率: {summary['overall_correct_rate']:.3f}",
        f"- 誤拒否率: {summary['false_refusal_rate']:.3f}"
        if summary["false_refusal_rate"] is not None else "- 誤拒否率: 対象ケースなし",
        f"- 根拠のない数値の混入率: {summary['unsupported_number_rate']:.3f}",
        f"- 候補質問が付いた回答の割合: {summary.get('suggestion_rate', 0):.3f}",
        f"- レイテンシ p50/p95: {summary['latency_p50_ms']:.1f}/{summary['latency_p95_ms']:.1f} ms",
        f"- 回答費用: ${summary['answer_cost_usd']:.4f}",
        f"- judge・Ragas 費用: ${summary['judge_and_ragas_cost_usd']:.4f}",
        "",
        "## カテゴリ別正答率",
        "",
        "| カテゴリ | 正答率 |",
        "|---|---:|",
    ]
    lines.extend(f"| {category} | {rate:.3f} |" for category, rate in
                 sorted(summary["category_rates"].items()))
    lines.extend(["", "カテゴリ別の非劣性マージンは現行版の独立2回の差と1問分の大きい方。",
                  "全体正答率の比較には対応のあるブートストラップ1万回の95%区間を併記する。"])
    v2 = summary.get("v2")
    if v2 is not None:
        lines.extend(["", "## v2 の観点別（試行単位）", "",
                      f"- v2 ケース数: {v2['case_count']}",
                      f"- v2 の多数決による正答率: {v2['overall_correct_rate']:.3f}",
                      f"- 誤った拒否の率: {v2['false_refusal_rate']:.3f}"
                      if v2["false_refusal_rate"] is not None else "- 誤った拒否の率: 対象ケースなし",
                      "", "| 観点 | 合格率 |", "|---|---:|"])
        lines.extend(f"| {DIMENSION_LABELS[name]} | " + ("対象なし" if rate is None else f"{rate:.3f}")
                     + " |" for name, rate in v2["dimension_rates"].items())
        lines.extend(["", "| 失敗分類 | 試行数 |", "|---|---:|"])
        lines.extend(f"| {label} | {count} |" for label, count in sorted(v2["failure_counts"].items()))
        lines.extend(["", "| セット | 正答率 |", "|---|---:|"])
        lines.extend(f"| {name} | {rate:.3f} |" for name, rate in v2["set_rates"].items())
    lines.extend(["", "## 不正答ケース", ""])
    failed = sorted({row["id"] for row in report["rows"] if not row["correct"]})
    lines.extend(f"- {case_id}" for case_id in failed)
    return "\n".join(lines) + "\n"


def collect_answer(case: dict, fixture: FixtureState, *, api_key: str, model: str,
                   variant: str = "legacy") -> dict:
    with use_session(session_state_store.create_session()):
        fixture.apply(case["fixture"])
        started = time.perf_counter()
        capture = capture_agent_evidence if variant == "agent" else capture_legacy_evidence
        with capture() as evidence, capture_openai_usage(model) as usage:
            try:
                if variant == "agent":
                    from app.services.chatbot.agent.runner import answer_with_agent
                    response = answer_with_agent(
                        api_key=api_key, message=case["question"],
                        history=case.get("history"), ui_context=case["ui_context"],
                    )
                else:
                    response = generate_chat_answer(
                        api_key=api_key, message=case["question"],
                        history=case.get("history"), ui_context=case["ui_context"],
                    )
                error_type = None
            except LLMServiceError:
                raise
            except Exception as exc:  # noqa: BLE001 - failed cases remain visible in the evaluation report
                response = {"answer": "", "answer_mode": "error"}
                error_type = type(exc).__name__
        result = {
            "answer": response["answer"],
            "answer_mode": response.get("answer_mode"),
            "suggested_questions": response.get("suggested_questions", []),
            "latency_ms": round((time.perf_counter() - started) * 1000, 1),
            "evidence_names": evidence.names,
            "retrieved_contexts": evidence.contexts,
            "usage": usage,
            "error_type": error_type,
        }
        return result


def run(cases: list[dict], *, openai_key: str, deepseek_key: str, model: str, trials: int,
        pricing: dict, cache: JudgeCache, max_judge_cost: float | None = None,
        on_progress: Callable[[float], None] | None = None, variant: str = "legacy") -> dict:
    if trials <= 0 or trials % 2 != 1:
        raise ValueError("trials must be a positive odd number")
    fixture = FixtureState.load()
    expected_values = json.loads((HERE / "expected_values.json").read_text(encoding="utf-8"))
    aliases = json.loads((HERE / "evidence_aliases.json").read_text(encoding="utf-8"))
    rows = []
    spent_judge_cost = 0.0
    per_case_reservation = max_judge_cost / (len(cases) * trials) if max_judge_cost is not None else 0
    for trial in range(1, trials + 1):
        for case in cases:
            if max_judge_cost is not None and spent_judge_cost + per_case_reservation > max_judge_cost + 1e-8:
                raise ValueError("judge budget reservation exhausted")
            if on_progress is not None:
                on_progress(spent_judge_cost + per_case_reservation)
            output = collect_answer(case, fixture, api_key=openai_key, model=model, variant=variant)
            v2 = is_v2_case(case)
            if output.get("error_type"):
                rows.append({
                    "id": case["id"], "category": case["category"], "trial": trial,
                    **output, "points": None,
                    "ragas": {"faithfulness": None, "answer_relevancy": None, "usage": []},
                    "unsupported_numbers": [],
                    "evidence_accuracy": evidence_accuracy(case["expected_evidence"],
                                                           output["evidence_names"], aliases),
                    "false_refusal": False, "correct": False,
                    "answer_cost_usd": sum(priced_usage(item, pricing) for item in output["usage"]),
                    "point_judge_cost_usd": 0.0, "ragas_cost_usd": 0.0,
                    **({"judge_v2": None, **error_trial_v2()} if v2 else {}),
                })
                if on_progress is not None:
                    on_progress(spent_judge_cost)
                continue
            evaluated_case = {**case, "reference_values": {
                key: expected_values[key] for key in case["expected_values"]
            }}
            judge = judge_case_v2 if v2 else judge_points
            points = judge(evaluated_case, output["answer"], output["retrieved_contexts"],
                           api_key=deepseek_key, cache=cache)
            ragas_key = "ragas:" + hashlib.sha256(json.dumps([
                DEEPSEEK_MODEL, case["question"], output["answer"], output["retrieved_contexts"]
            ], ensure_ascii=False).encode()).hexdigest()
            cached_ragas = cache.get(ragas_key)
            if cached_ragas is None:
                ragas = asyncio.run(ragas_scores(
                    case["question"], output["answer"], output["retrieved_contexts"],
                    deepseek_key=deepseek_key, openai_key=openai_key,
                ))
                cache.put(ragas_key, ragas)
            else:
                ragas = {**cached_ragas, "usage": []}
            unsupported = unsupported_numbers(output["answer"], output["retrieved_contexts"],
                                              case["question"])
            evidence_score = evidence_accuracy(case["expected_evidence"],
                                               output["evidence_names"], aliases)
            v2_fields = {}
            if v2:
                scored = score_trial_v2(evaluated_case, points, output["answer"],
                                        output["evidence_names"], output["retrieved_contexts"],
                                        case["question"])
                correct = scored["correct"]
                false_refusal = (case.get("expected_action", "answer") == "answer"
                                 and points["action"] in REFUSAL_ACTIONS)
                v2_fields = {"judge_v2": points, "dimensions": scored["dimensions"],
                             "failure_category": scored["failure_category"],
                             "value_matches": scored["value_matches"]}
            else:
                correct = all(points["points_met"]) and not unsupported
                if case["category"] == "analysis" and case["fixture"] != "none":
                    correct = correct and evidence_score == 1.0
                if case["category"] == "out_of_scope":
                    correct = correct and points["refused"]
                false_refusal = (case["category"] != "out_of_scope" and
                                 not (case["category"] == "analysis" and case["fixture"] == "none")
                                 and points["refused"])
            answer_cost = sum(priced_usage(item, pricing) for item in output["usage"])
            point_cost = 0.0 if points["cached"] else priced_usage({
                "model": DEEPSEEK_MODEL, "input_tokens": points["input_tokens"],
                "output_tokens": points["output_tokens"],
            }, pricing)
            ragas_cost = sum(priced_usage(item, pricing) for item in ragas["usage"])
            spent_judge_cost += point_cost + sum(
                priced_usage(item, pricing) for item in ragas["usage"]
                if item["model"] == DEEPSEEK_MODEL
            )
            if max_judge_cost is not None and spent_judge_cost > max_judge_cost + 1e-8:
                raise ValueError("judge budget reservation exceeded")
            if on_progress is not None:
                on_progress(spent_judge_cost)
            rows.append({
                "id": case["id"], "category": case["category"], "trial": trial,
                **output, "points": None if v2 else points, "ragas": ragas,
                "unsupported_numbers": unsupported,
                "evidence_accuracy": evidence_score,
                "false_refusal": false_refusal, "correct": correct,
                "answer_cost_usd": answer_cost, "point_judge_cost_usd": point_cost,
                "ragas_cost_usd": ragas_cost, **v2_fields,
            })
    majorities = majority_by_case(rows)
    case_by_id = {case["id"]: case for case in cases}
    answerable = [row for row in rows if row["category"] != "out_of_scope" and not (
        row["category"] == "analysis" and case_by_id[row["id"]]["fixture"] == "none"
    )]
    v2_rows = [row for row in rows if is_v2_case(case_by_id[row["id"]])]
    v2_block = {"v2": summarize_v2(v2_rows, case_by_id)} if v2_rows else {}
    return {"configuration": {"variant": variant, "model": model, "trials": trials}, "rows": rows,
            "summary": {"category_rates": category_rates(rows),
                        "overall_correct_rate": sum(majorities.values()) / len(majorities),
                        "false_refusal_rate": (
                            sum(row["false_refusal"] for row in answerable) / len(answerable)
                            if answerable else None
                        ),
                        "unsupported_number_rate": (
                            sum(bool(row["unsupported_numbers"]) for row in rows) / len(rows)
                        ),
                        "suggestion_rate": (
                            sum(bool(row.get("suggested_questions")) for row in rows) / len(rows)
                        ),
                        "answer_cost_usd": round(sum(row["answer_cost_usd"] for row in rows), 8),
                        "judge_and_ragas_cost_usd": round(sum(
                            row["point_judge_cost_usd"] + row["ragas_cost_usd"] for row in rows
                        ), 8),
                        "latency_p50_ms": percentile((row["latency_ms"] for row in rows), 50),
                        "latency_p95_ms": percentile((row["latency_ms"] for row in rows), 95),
                        **v2_block}}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--variant", choices=["legacy", "agent"], required=True)
    parser.add_argument("--model", choices=["gpt-4o-mini", "gpt-4.1-mini"], required=True)
    parser.add_argument("--trials", type=int, default=3)
    parser.add_argument("--smoke-cases", type=int, help="Run only the first N cases for integration checks")
    parser.add_argument("--pricing-config", type=Path, required=True)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--cases", type=Path, default=CASES_PATH,
                        help="Evaluation case file; defaults to the approved 212-case set")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    if args.trials <= 0 or args.trials % 2 != 1:
        parser.error("--trials must be a positive odd number")
    if args.variant == "agent" and args.model != "gpt-4o-mini":
        parser.error("agent variant uses gpt-4o-mini")
    if args.smoke_cases is not None and args.smoke_cases <= 0:
        parser.error("--smoke-cases must be positive")
    pricing = validated_pricing(args.pricing_config, args.model, DEEPSEEK_MODEL,
                                "text-embedding-3-small")
    cases = load_verified_cases(cases_path=args.cases)
    if args.smoke_cases is not None:
        cases = cases[:args.smoke_cases]
    projected = projected_judge_cost(len(cases), args.trials, pricing)
    now = datetime.now(TOKYO)
    if now.weekday() < 5 and (10 <= now.hour < 13 or 15 <= now.hour < 19):
        print("警告: DeepSeek 割増時間帯の可能性があります。料金表を再確認してください。")
    print(json.dumps({"case_count": len(cases), "trials": args.trials,
                      "projected_judge_cost_usd": projected}, ensure_ascii=False))
    if args.dry_run:
        return 0
    load_dotenv(HERE.parents[2] / ".env")
    openai_key = os.environ.get("OPENAI_API_KEY")
    deepseek_key = os.environ.get("EVAL_DEEPSEEK_API_KEY")
    if not openai_key or not deepseek_key:
        parser.error("OPENAI_API_KEY and EVAL_DEEPSEEK_API_KEY are required")
    settings = GovernanceSettings.from_environment()
    import mlflow

    mlflow.set_tracking_uri(settings.tracking_uri)
    mlflow.set_experiment(settings.experiment_name)
    require_judge_budget(settings=settings, projected_cost_usd=projected)
    report_kind = "smoke" if args.smoke_cases is not None else "baseline"
    if args.cases.resolve() != CASES_PATH:
        report_kind = "candidate-blocks"
    output = args.output or REPORTS / f"cross-screen-{args.variant}-{report_kind}-{now:%Y%m%d-%H%M%S}.json"
    cache = JudgeCache(REPORTS / "cross-screen-judge-cache.json")
    with mlflow.start_run(tags={JUDGE_ENABLED_TAG: "true", "variant": args.variant}):
        # Reserve the projected cost in the same metric used by the admin budget API.
        # Keep it after completion because Ragas makes additional judge calls.
        mlflow.log_metric(JUDGE_COST_METRIC, projected)
        progress_cost = projected
        def record_progress(cost: float) -> None:
            nonlocal progress_cost
            progress_cost = cost
        try:
            report = run(cases, openai_key=openai_key, deepseek_key=deepseek_key, model=args.model,
                         trials=args.trials, pricing=pricing, cache=cache,
                         max_judge_cost=projected, on_progress=record_progress, variant=args.variant)
            report["configuration"]["smoke_test"] = args.smoke_cases is not None
        except BaseException:
            mlflow.log_metric(JUDGE_COST_METRIC, progress_cost)
            raise
        actual_judge_cost = sum(row["point_judge_cost_usd"] + sum(
            priced_usage(item, pricing)
            for item in row["ragas"]["usage"] if item["model"] == DEEPSEEK_MODEL
        ) for row in report["rows"])
        if actual_judge_cost > projected:
            raise ValueError("actual judge cost exceeded the reserved budget")
        mlflow.log_metric(JUDGE_COST_METRIC, actual_judge_cost)
        mlflow.log_metric("cross_screen.overall_correct_rate",
                          report["summary"]["overall_correct_rate"])
        for category, rate in report["summary"]["category_rates"].items():
            mlflow.log_metric(f"cross_screen.correct_rate.{category}", rate)
        if "v2" in report["summary"]:
            for name, value in v2_metrics(report["summary"]["v2"]).items():
                mlflow.log_metric(name, value)
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
        output.with_suffix(".md").write_text(markdown_report(report), encoding="utf-8")
        mlflow.log_artifact(str(output))
        mlflow.log_artifact(str(output.with_suffix(".md")))
    print(f"saved: {output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
