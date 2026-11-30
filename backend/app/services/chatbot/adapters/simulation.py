"""Convert what-if simulation output into immutable chatbot evidence."""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from numbers import Real

from app.services.chatbot.evidence import AnalysisEvidence


_LIMIT = "入力条件に基づくwhat-if試算であり、政策の因果効果や実現後の効果を保証しない。"


def build_simulation_evidence(
    result: Mapping[str, object] | None, context_version: str | None
) -> list[AnalysisEvidence]:
    if result is None or not isinstance(result, Mapping):
        raise ValueError("result is required and must be a mapping")
    if context_version is None or not str(context_version).strip():
        raise ValueError("context_version is required")

    for field in ("region", "target", "unit", "baseline", "after", "delta"):
        if result.get(field) is None:
            raise ValueError(f"result.{field} is required")
    baseline = result["baseline"]
    if not isinstance(baseline, Mapping):
        raise ValueError("result.baseline must be a mapping")
    for field in ("predicted", "actual"):
        if baseline.get(field) is None:
            raise ValueError(f"result.baseline.{field} is required")

    region, target, unit = str(result["region"]), str(result["target"]), str(result["unit"])
    if not region.strip() or not target.strip() or not unit.strip():
        raise ValueError("result region, target, and unit must not be empty")

    fields = (
        ("分析時点の推計値", baseline["predicted"], "simulation_result.baseline.predicted"),
        ("分析時点の実績値", baseline["actual"], "simulation_result.baseline.actual"),
        ("変更後の試算値", result["after"], "simulation_result.after"),
        ("試算変化量", result["delta"], "simulation_result.delta"),
    )
    items = [
        AnalysisEvidence(region, target, metric, value, unit, provenance, _LIMIT, str(context_version))
        for metric, value, provenance in fields
        if isinstance(value, Real) and not isinstance(value, bool) and math.isfinite(float(value))
    ]

    for collection_name, identity_field in (("variable_effects", "name"), ("pc_effects", "pc")):
        collection = result.get(collection_name, [])
        if collection is None or isinstance(collection, (str, bytes)) or not isinstance(collection, Sequence):
            raise ValueError(f"result.{collection_name} must be a sequence")
        for index, raw_effect in enumerate(collection):
            if not isinstance(raw_effect, Mapping):
                raise ValueError(f"result.{collection_name}[{index}] must be a mapping")
            identity = raw_effect.get(identity_field)
            effect = raw_effect.get("target_delta")
            if identity is None or effect is None:
                raise ValueError(f"result.{collection_name}[{index}] is missing required values")
            if not isinstance(effect, Real) or isinstance(effect, bool) or not math.isfinite(float(effect)):
                continue
            items.append(
                AnalysisEvidence(
                    region, target, f"{identity}による試算変化量", effect, unit,
                    f"simulation_result.{collection_name}[{index}].target_delta", _LIMIT,
                    str(context_version),
                )
            )
    return items
