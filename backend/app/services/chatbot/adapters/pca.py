"""Convert PCA output for one region into compact LLM evidence."""

from __future__ import annotations

import math
from collections.abc import Mapping
from numbers import Real
from typing import Any

from app.services.analysis.pca import compute_pc_deviation_scores
from app.services.chatbot.evidence import AnalysisEvidence


_LIMIT = (
    "PCAは相関構造を要約する探索的分析である。主成分の符号は任意で、"
    "偏差や寄与率は因果関係または施策効果を示さない。"
)


def _component_label(labels: Mapping[str, str] | None, index: int) -> str:
    pc_name = f"PC{index + 1}"
    if not labels:
        return pc_name
    for key in (pc_name, str(index + 1), str(index)):
        label = labels.get(key)
        if label and str(label).strip():
            return f"{pc_name}（{str(label).strip()}）"
    return pc_name


def build_pca_evidence(
    pca_result: dict[str, Any] | None,
    region: str,
    context_version: str,
    n_components: int | None = None,
    labels: Mapping[str, str] | None = None,
) -> list[AnalysisEvidence]:
    """Return selected-region PCA facts without exposing the full score table."""

    if pca_result is None:
        raise ValueError("PCAの結果がありません。先にPCAを実行してください。")

    regions = list(pca_result.get("regions") or [])
    if region not in regions:
        raise ValueError(f"地域 '{region}' がPCAの結果に見つかりません。")

    ratios = list(pca_result.get("explained_variance_ratio") or [])
    scores = pca_result.get("scores")
    if not ratios or not scores:
        raise ValueError("PCAの結果に必要な成分情報がありません。")

    count = len(ratios) if n_components is None else n_components
    if not isinstance(count, int) or isinstance(count, bool) or count < 1:
        raise ValueError("n_componentsは1以上の整数でなければなりません。")
    if count > len(ratios):
        raise ValueError("n_componentsがPCAの成分数を超えています。")

    deviation = compute_pc_deviation_scores(scores, regions, count)
    selected_index = deviation["regions"].index(region)
    selected_scores = deviation["deviation_scores"][selected_index]
    source_sheet = str(pca_result.get("source_sheet") or "unspecified")
    provenance = f"pca_result:{source_sheet}"
    evidence: list[AnalysisEvidence] = []

    for index in range(count):
        target = _component_label(labels, index)
        deviation_value = selected_scores[index]
        if isinstance(deviation_value, Real) and not isinstance(deviation_value, bool) and math.isfinite(float(deviation_value)):
            evidence.append(
                AnalysisEvidence(
                    region=region,
                    target=target,
                    metric="主成分偏差値",
                    value=deviation_value,
                    unit="偏差値（平均50、標準偏差10）",
                    provenance=provenance,
                    interpretation_limit=_LIMIT,
                    context_version=context_version,
                )
            )
        ratio = ratios[index]
        if isinstance(ratio, Real) and not isinstance(ratio, bool) and math.isfinite(float(ratio)):
            evidence.append(
                AnalysisEvidence(
                    region=region,
                    target=target,
                    metric="説明分散比",
                    value=ratio,
                    unit="比率（1.0 = 100%）",
                    provenance=provenance,
                    interpretation_limit=_LIMIT,
                    context_version=context_version,
                )
            )

    return evidence
