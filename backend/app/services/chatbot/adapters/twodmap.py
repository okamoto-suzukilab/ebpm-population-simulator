"""Convert a 2D-map dataset into immutable chatbot evidence."""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from numbers import Real

from app.services.chatbot.evidence import AnalysisEvidence


_LIMIT = "4象限のx軸は標準化値、y軸は寄与度である。寄与度は統計モデル上の関連であり、因果効果ではない。"
_MAX_POINTS = 10


def build_twodmap_evidence(
    dataset: Mapping[str, object] | None, context_version: str | None
) -> list[AnalysisEvidence]:
    if dataset is None or not isinstance(dataset, Mapping):
        raise ValueError("dataset is required and must be a mapping")
    if context_version is None or not str(context_version).strip():
        raise ValueError("context_version is required")

    region = dataset.get("region")
    target = dataset.get("target")
    points = dataset.get("points")
    if region is None or not str(region).strip():
        raise ValueError("dataset.region is required")
    if target is None or not str(target).strip():
        raise ValueError("dataset.target is required")
    if points is None or isinstance(points, (str, bytes)) or not isinstance(points, Sequence):
        raise ValueError("dataset.points is required and must be a sequence")
    if not points:
        raise ValueError("dataset.points must not be empty")

    validated_points = []
    for index, raw_point in enumerate(points):
        if raw_point is None or not isinstance(raw_point, Mapping):
            raise ValueError(f"dataset.points[{index}] must be a mapping")
        name = raw_point.get("name")
        if name is None or not str(name).strip():
            raise ValueError(f"dataset.points[{index}].name is required")
        for field in ("x", "y", "quadrant"):
            if raw_point.get(field) is None:
                raise ValueError(f"dataset.points[{index}].{field} is required")
        if not all(
            isinstance(raw_point.get(field), Real)
            and not isinstance(raw_point.get(field), bool)
            and math.isfinite(float(raw_point[field]))
            for field in ("x", "y")
        ):
            continue
        validated_points.append((index, raw_point))

    selected_points = sorted(
        validated_points,
        key=lambda item: abs(float(item[1].get("y", 0.0))),
        reverse=True,
    )[:_MAX_POINTS]
    items: list[AnalysisEvidence] = []
    for index, raw_point in selected_points:
        name = raw_point["name"]
        for field, unit, label in (("x", "標準化値（平均0・標準偏差1）", "標準化値"), ("y", "%ポイント / 標準化値1単位", "寄与度"), ("quadrant", "象限", "象限")):
            value = raw_point.get(field)
            if value is None:
                raise ValueError(f"dataset.points[{index}].{field} is required")
            items.append(
                AnalysisEvidence(
                    region=str(region),
                    target=str(target),
                    metric=f"{name}の{label}",
                    value=value,
                    unit=unit,
                    provenance=f"twodmap_dataset.points[{index}].{field}",
                    interpretation_limit=_LIMIT,
                    context_version=str(context_version),
                )
            )
    return items
