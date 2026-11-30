"""Convert the overview analysis for one region into compact LLM evidence."""

from __future__ import annotations

import pandas as pd

from app.services.analysis.overview import build_region_overview
from app.services.chatbot.evidence import AnalysisEvidence


_LIMIT = (
    "記述統計による地域間比較であり、指標間の因果関係や施策の効果を示すものではない。"
)


def build_overview_evidence(
    df: pd.DataFrame,
    region: str,
    context_version: str,
    compare_region: str | None = None,
) -> list[AnalysisEvidence]:
    """Return overview facts for ``region`` without modifying ``df``.

    Only the selected region's values and compact comparison statistics are
    exposed.  The source DataFrame and the full municipality table are never
    included in the returned evidence.
    """

    overview = build_region_overview(df, region, compare_region)
    provenance = "overview:build_region_overview"
    evidence: list[AnalysisEvidence] = []

    for item in overview["metrics"]:
        target = str(item["metric"])
        selected_value = item.get("selected_value")
        if selected_value is None:
            continue

        evidence.append(
            AnalysisEvidence(
                region=region,
                target=target,
                metric="対象地域の値",
                value=selected_value,
                unit="比率（1.0 = 100%）",
                provenance=provenance,
                interpretation_limit=_LIMIT,
                context_version=context_version,
            )
        )

        if item.get("deviation_score") is not None:
            evidence.append(
                AnalysisEvidence(
                    region=region,
                    target=target,
                    metric="地域間偏差値",
                    value=item["deviation_score"],
                    unit="偏差値（平均50、標準偏差10）",
                    provenance=provenance,
                    interpretation_limit=_LIMIT,
                    context_version=context_version,
                )
            )

        if item.get("rank") is not None:
            evidence.append(
                AnalysisEvidence(
                    region=region,
                    target=target,
                    metric="値の降順順位",
                    value=item["rank"],
                    unit="位（同順位は最小順位）",
                    provenance=provenance,
                    interpretation_limit=_LIMIT,
                    context_version=context_version,
                )
            )

        if compare_region and item.get("compare_value") is not None:
            evidence.append(AnalysisEvidence(
                region=region, target=target, metric=f"比較地域（{compare_region}）の値",
                value=item["compare_value"], unit="比率（1.0 = 100%）",
                provenance=provenance, interpretation_limit=_LIMIT, context_version=context_version,
            ))
        if compare_region and item.get("diff_vs_compare") is not None:
            evidence.append(AnalysisEvidence(
                region=region, target=target, metric=f"比較地域（{compare_region}）との差",
                value=item["diff_vs_compare"], unit="比率の差（1.0 = 100ポイント）",
                provenance=provenance, interpretation_limit=_LIMIT, context_version=context_version,
            ))

    return evidence
