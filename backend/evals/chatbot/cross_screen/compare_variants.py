"""Compare the three-trial agent evaluation against the frozen legacy baselines."""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

from evals.chatbot.cross_screen.preflight import HERE, load_verified_cases
from evals.chatbot.cross_screen.scorers import (
    category_rates,
    majority_by_case,
    noninferiority_margins,
    paired_bootstrap_interval,
)
from evals.chatbot.numeric_grounding import unsupported_numbers


def _validated_rows(report: dict, variant: str, cases: list[dict]) -> list[dict]:
    config = report.get("configuration", {})
    if (config.get("variant"), config.get("model"), config.get("trials")) != (
        variant, "gpt-4o-mini", 3
    ) or config.get("smoke_test"):
        raise ValueError(f"{variant} report must be a full gpt-4o-mini three-trial run")
    by_id = {case["id"]: case for case in cases}
    seen: Counter[str] = Counter()
    trials: dict[str, set[int]] = {case_id: set() for case_id in by_id}
    rows = report["rows"]
    for row in rows:
        case_id = row["id"]
        if case_id not in by_id or row["category"] != by_id[case_id]["category"]:
            raise ValueError(f"unknown or mismatched case: {case_id}")
        seen[case_id] += 1
        trials[case_id].add(row["trial"])
    if set(seen) != set(by_id) or any(
        count != 3 or trials[case_id] != {1, 2, 3} for case_id, count in seen.items()
    ):
        raise ValueError(f"{variant} report does not contain exactly three trials per approved case")
    return rows


def _rescore_saved_answers(rows: list[dict], cases: list[dict]) -> list[dict]:
    """Apply the current scoring rules to saved answers without another API call."""
    by_id = {case["id"]: case for case in cases}
    rescored = []
    for row in rows:
        case = by_id[row["id"]]
        unsupported = unsupported_numbers(
            row["answer"], row["retrieved_contexts"], case["question"]
        )
        points = row.get("points")
        correct = bool(points) and all(points["points_met"]) and not unsupported
        if case["category"] == "analysis" and case["fixture"] != "none":
            correct = correct and row["evidence_accuracy"] == 1.0
        if case["category"] == "out_of_scope":
            correct = correct and bool(points and points["refused"])
        if row.get("error_type"):
            correct = False
        rescored.append({**row, "unsupported_numbers": unsupported, "correct": correct})
    return rescored


def compare(first: dict, second: dict, agent: dict, cases: list[dict]) -> dict:
    first_rows = _rescore_saved_answers(_validated_rows(first, "legacy", cases), cases)
    second_rows = _rescore_saved_answers(_validated_rows(second, "legacy", cases), cases)
    agent_rows = _rescore_saved_answers(_validated_rows(agent, "agent", cases), cases)
    first_votes = majority_by_case(first_rows)
    legacy_votes = majority_by_case(second_rows)
    agent_votes = majority_by_case(agent_rows)
    if first_votes.keys() != legacy_votes.keys() or legacy_votes.keys() != agent_votes.keys():
        raise ValueError("evaluation case IDs differ")
    margins = noninferiority_margins(first_rows, second_rows)
    legacy_rates = category_rates(second_rows)
    agent_rates = category_rates(agent_rows)
    category_passes = {
        category: agent_rates[category] >= legacy_rates[category] - margin - 1e-12
        for category, margin in margins.items()
    }
    legacy_overall = sum(legacy_votes.values()) / len(legacy_votes)
    agent_overall = sum(agent_votes.values()) / len(agent_votes)
    legacy_unsupported = sum(bool(row["unsupported_numbers"]) for row in second_rows) / len(second_rows)
    agent_unsupported = sum(bool(row["unsupported_numbers"]) for row in agent_rows) / len(agent_rows)
    passed = (all(category_passes.values()) and agent_overall > legacy_overall
              and agent_unsupported <= legacy_unsupported)
    by_id = {case["id"]: case for case in cases}
    regressions = [
        {"id": case_id, "category": by_id[case_id]["category"]}
        for case_id in sorted(legacy_votes)
        if legacy_votes[case_id] and not agent_votes[case_id]
    ]
    improvements = [case_id for case_id in sorted(legacy_votes)
                    if not legacy_votes[case_id] and agent_votes[case_id]]
    return {
        "case_count": len(cases), "trials": 3,
        "legacy_first_overall": sum(first_votes.values()) / len(first_votes),
        "legacy_overall": legacy_overall, "agent_overall": agent_overall,
        "paired_bootstrap_95pct": paired_bootstrap_interval(legacy_votes, agent_votes),
        "legacy_category_rates": legacy_rates, "agent_category_rates": agent_rates,
        "noninferiority_margins": margins, "category_passes": category_passes,
        "legacy_unsupported_number_rate": legacy_unsupported,
        "agent_unsupported_number_rate": agent_unsupported,
        "legacy_false_refusal_rate": second["summary"]["false_refusal_rate"],
        "agent_false_refusal_rate": agent["summary"]["false_refusal_rate"],
        "legacy_latency_p50_ms": second["summary"]["latency_p50_ms"],
        "legacy_latency_p95_ms": second["summary"]["latency_p95_ms"],
        "agent_latency_p50_ms": agent["summary"]["latency_p50_ms"],
        "agent_latency_p95_ms": agent["summary"]["latency_p95_ms"],
        "legacy_answer_cost_usd": second["summary"]["answer_cost_usd"],
        "legacy_judge_and_ragas_cost_usd": second["summary"]["judge_and_ragas_cost_usd"],
        "agent_answer_cost_usd": agent["summary"]["answer_cost_usd"],
        "agent_judge_and_ragas_cost_usd": agent["summary"]["judge_and_ragas_cost_usd"],
        "legacy_cost_per_case_three_trials_usd": (
            second["summary"]["answer_cost_usd"] + second["summary"]["judge_and_ragas_cost_usd"]
        ) / len(cases),
        "agent_cost_per_case_three_trials_usd": (
            agent["summary"]["answer_cost_usd"] + agent["summary"]["judge_and_ragas_cost_usd"]
        ) / len(cases),
        "agent_suggestion_rate": agent["summary"].get("suggestion_rate", 0),
        "agent_error_counts": dict(Counter(row["error_type"] for row in agent_rows if row.get("error_type"))),
        "regressions": regressions, "improvements": improvements,
        "passed": passed,
    }


def markdown_report(result: dict) -> str:
    def pct(value: float) -> str:
        return f"{value * 100:.2f}%"

    lines = [
        "# S4 チャットボット新旧比較",
        "",
        f"- 対象: 承認済み {result['case_count']} 問、各 {result['trials']} 試行、gpt-4o-mini",
        "- 現行版: S2 の独立2回目。1回目との差から非劣性マージンを固定",
        "- 現行版の保存済み回答は S3 の数値検出器で再採点（回答の再生成なし）",
        f"- 判定: {'合格' if result['passed'] else '不合格'}",
        "",
        "| 指標 | 現行版 | エージェント | 合格条件 |",
        "|---|---:|---:|---|",
    ]
    for category in sorted(result["noninferiority_margins"]):
        lines.append(
            f"| {category} 正答率 | {pct(result['legacy_category_rates'][category])} | "
            f"{pct(result['agent_category_rates'][category])} | "
            f"現行版 − {pct(result['noninferiority_margins'][category])} 以上: "
            f"{'達成' if result['category_passes'][category] else '未達'} |"
        )
    lines.extend([
        f"| 全体正答率 | {pct(result['legacy_overall'])} | {pct(result['agent_overall'])} | 現行版超 |",
        f"| 根拠のない数値の混入率 | {pct(result['legacy_unsupported_number_rate'])} | "
        f"{pct(result['agent_unsupported_number_rate'])} | 現行版以下 |",
        "",
        f"対応のあるブートストラップ1万回による正答率差の95%区間（参考）: "
        f"{pct(result['paired_bootstrap_95pct'][0])}〜{pct(result['paired_bootstrap_95pct'][1])}。",
        "",
        "## 参考指標・費用",
        "",
        "| 指標 | 現行版 | エージェント |",
        "|---|---:|---:|",
        f"| 誤拒否率 | {pct(result['legacy_false_refusal_rate'])} | "
        f"{pct(result['agent_false_refusal_rate'])} |",
        f"| レイテンシ p50 / p95 | {result['legacy_latency_p50_ms']:.0f} / "
        f"{result['legacy_latency_p95_ms']:.0f} ms | {result['agent_latency_p50_ms']:.0f} / "
        f"{result['agent_latency_p95_ms']:.0f} ms |",
        f"| 回答生成費用 | ${result['legacy_answer_cost_usd']:.4f} | "
        f"${result['agent_answer_cost_usd']:.4f} |",
        f"| judge・Ragas 費用 | ${result['legacy_judge_and_ragas_cost_usd']:.4f} | "
        f"${result['agent_judge_and_ragas_cost_usd']:.4f} |",
        f"| 1問・3試行あたり費用 | ${result['legacy_cost_per_case_three_trials_usd']:.5f} | "
        f"${result['agent_cost_per_case_three_trials_usd']:.5f} |",
        "",
        f"候補質問の付いたエージェント回答: {pct(result['agent_suggestion_rate'])}。",
        f"エージェントの例外: {result['agent_error_counts']}。",
        "上記費用は API usage と料金設定による推計であり請求額ではない。現行版の judge・Ragas はキャッシュ再利用を含むため、単価の直接比較には使わない。",
        "",
        "## 悪化した問",
        "",
    ])
    lines.extend(f"- {row['id']} ({row['category']})" for row in result["regressions"])
    if not result["regressions"]:
        lines.append("- なし")
    lines.extend(["", f"改善した問: {len(result['improvements'])} 件。", ""])
    if result["passed"]:
        lines.append("合格につき `CHATBOT_AGENT_ENABLED` の既定値を true に切り替える。")
    else:
        lines.append("不合格のため既定値は切り替えない。悪化した問の回答と根拠をローカルの詳細レポートで調べ、修正後に再評価する。")
    return "\n".join(lines) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--legacy-first", type=Path, required=True)
    parser.add_argument("--legacy-second", type=Path, required=True)
    parser.add_argument("--agent", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    reports = [json.loads(path.read_text(encoding="utf-8"))
               for path in (args.legacy_first, args.legacy_second, args.agent)]
    result = compare(*reports, load_verified_cases())
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(markdown_report(result), encoding="utf-8")
    args.output.with_suffix(".json").write_text(
        json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(f"{'PASS' if result['passed'] else 'FAIL'}: {args.output}")


if __name__ == "__main__":
    main()
