"""Convert Impact analysis output into immutable chatbot evidence."""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from numbers import Real

from app.services.chatbot.evidence import AnalysisEvidence


_LIMIT = "係数・寄与度は統計モデル上の関連を示す値であり、因果効果ではない。"
_MAX_FEATURES = 10


def _required_mapping(value: object, name: str) -> Mapping[str, object]:
    if value is None or not isinstance(value, Mapping):
        raise ValueError(f"{name} is required and must be a mapping")
    return value


def _required_sequence(value: object, name: str) -> Sequence[object]:
    if value is None or isinstance(value, (str, bytes)) or not isinstance(value, Sequence):
        raise ValueError(f"{name} is required and must be a sequence")
    return value


def build_impact_evidence(
    impact_result: Mapping[str, object] | None,
    target: str | None,
    context_version: str | None,
    region: str | None = None,
) -> list[AnalysisEvidence]:
    """Extract contribution coefficients and model fit for ``target``."""

    result = _required_mapping(impact_result, "impact_result")
    if target is None or not str(target).strip():
        raise ValueError("target is required")
    if context_version is None or not str(context_version).strip():
        raise ValueError("context_version is required")

    targets = _required_mapping(result.get("targets"), "impact_result.targets")
    derived = result.get("derived_contributions")
    derived_map = {} if derived is None else _required_mapping(derived, "impact_result.derived_contributions")
    target_block = targets.get(target)
    if target_block is not None:
        target_data = _required_mapping(target_block, f"impact_result.targets.{target}")
        contributions = _required_mapping(
            target_data.get("contributions"), f"impact_result.targets.{target}.contributions"
        )
        provenance_prefix = f"impact_result.targets.{target}"
        contribution_path = f"{provenance_prefix}.contributions.values"
    elif target in derived_map:
        target_data = None
        contributions = _required_mapping(
            derived_map.get(target), f"impact_result.derived_contributions.{target}"
        )
        provenance_prefix = f"impact_result.derived_contributions.{target}"
        contribution_path = f"{provenance_prefix}.values"
    else:
        raise ValueError(f"target '{target}' is missing from impact_result")

    labels = _required_sequence(contributions.get("labels"), f"{provenance_prefix}.labels")
    values = _required_sequence(contributions.get("values"), f"{provenance_prefix}.values")
    if not labels or len(labels) != len(values):
        raise ValueError("contribution labels and values must be non-empty and have equal length")
    if any(label is None or not str(label).strip() for label in labels):
        raise ValueError("contribution labels must not contain missing or empty values")
    evidence_region = region if region is not None and str(region).strip() else "全地域"
    finite_contributions = [
        (index, label, value)
        for index, (label, value) in enumerate(zip(labels, values))
        if isinstance(value, Real) and not isinstance(value, bool) and math.isfinite(float(value))
    ]
    ranked = sorted(
        finite_contributions,
        key=lambda item: abs(float(item[2])),
        reverse=True,
    )[:_MAX_FEATURES]
    items = [
        AnalysisEvidence(
            region=evidence_region,
            target=str(target),
            metric=f"{label}の寄与度",
            value=value,
            unit="%ポイント / 標準化値1単位",
            provenance=f"{contribution_path}[{index}]",
            interpretation_limit=_LIMIT,
            context_version=str(context_version),
        )
        for index, label, value in ranked
    ]

    if target_data is not None and "adj_r_squared" in target_data:
        adjusted_r2 = target_data["adj_r_squared"]
        if isinstance(adjusted_r2, Real) and not isinstance(adjusted_r2, bool) and math.isfinite(float(adjusted_r2)):
            items.append(
                AnalysisEvidence(
                    region=evidence_region,
                    target=str(target),
                    metric="自由度調整済み決定係数",
                    value=adjusted_r2,
                    unit="比率",
                    provenance=f"{provenance_prefix}.adj_r_squared",
                    interpretation_limit="モデルの当てはまりを示す指標であり、因果関係や将来予測精度を保証しない。",
                    context_version=str(context_version),
                )
            )
    return items
