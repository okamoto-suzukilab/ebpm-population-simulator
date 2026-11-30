"""Read-only TwoDMap capability handlers for validated operation plans."""

from __future__ import annotations

import copy
import math
from collections.abc import Mapping, Sequence
from numbers import Integral, Real
from types import MappingProxyType
from typing import Any

from app.services.chatbot.labels import SCREEN_LABELS
from app.services.chatbot.planner.execution import CapabilityHandler


X_UNIT = "標準化値（平均0・標準偏差1）"
Y_UNIT = "%ポイント / 標準化値1単位"
QUADRANTS = ("強み×機会", "弱み×機会", "弱み×脅威", "強み×脅威")


def _finite(value: object, field: str) -> float:
    if not isinstance(value, Real) or isinstance(value, bool):
        raise ValueError(f"{field} must be a number")
    result = float(value)
    if not math.isfinite(result):
        raise ValueError(f"{field} must be finite")
    return result


def _component(value: object) -> int:
    if not isinstance(value, Integral) or isinstance(value, bool) or int(value) < 0:
        raise ValueError("dominant_pc must be a non-negative integer")
    return int(value)


def _expected_quadrant(x: float, y: float) -> str:
    if x >= 0 and y >= 0:
        return "強み×機会"
    if x < 0 and y >= 0:
        return "弱み×機会"
    if x < 0 and y < 0:
        return "弱み×脅威"
    return "強み×脅威"


class _Point:
    __slots__ = ("dominant_component", "feature", "quadrant", "x", "y")

    def __init__(self, raw: Mapping[str, Any], index: int) -> None:
        self.feature = str(raw.get("name") or "").strip()
        if not self.feature:
            raise ValueError(f"points[{index}].name must not be empty")
        self.y = _finite(raw.get("y"), f"points[{index}].y")
        raw_x = raw.get("x")
        self.x = None if raw_x is None else _finite(raw_x, f"points[{index}].x")
        raw_quadrant = raw.get("quadrant")
        self.quadrant = None if raw_quadrant is None else str(raw_quadrant).strip()
        if self.x is None:
            if self.quadrant is not None:
                raise ValueError("a point without x must not have a quadrant")
        elif self.quadrant != _expected_quadrant(self.x, self.y):
            raise ValueError(f"points[{index}].quadrant does not match its coordinates")
        self.dominant_component = _component(raw.get("dominant_pc", 0))


class _TwoDMapSource:
    __slots__ = ("by_feature", "points", "region", "target")

    def __init__(self, dataset: Mapping[str, Any]) -> None:
        copied = copy.deepcopy(dict(dataset))
        self.region = str(copied.get("region") or "").strip()
        self.target = str(copied.get("target") or "").strip()
        if not self.region or not self.target:
            raise ValueError("TwoDMap dataset requires region and target")
        raw_points = copied.get("points")
        if (
            not isinstance(raw_points, Sequence)
            or isinstance(raw_points, (str, bytes, bytearray))
            or not raw_points
        ):
            raise ValueError("TwoDMap dataset requires non-empty points")
        points = tuple(
            _Point(raw, index)
            for index, raw in enumerate(raw_points)
            if isinstance(raw, Mapping)
        )
        if len(points) != len(raw_points):
            raise ValueError("TwoDMap points must be mappings")
        names = tuple(point.feature for point in points)
        if len(names) != len(set(names)):
            raise ValueError("TwoDMap feature names must be unique")
        self.points = points
        self.by_feature = MappingProxyType({point.feature: point for point in points})

    def bind(self, arguments: Mapping[str, object]) -> None:
        region = str(arguments.get("region") or "").strip()
        target = str(arguments.get("target") or "").strip()
        if region != self.region:
            raise ValueError(f"地域「{region}」が4象限結果と一致しません。")
        if target != self.target:
            raise ValueError(f"目的変数「{target}」が4象限結果と一致しません。")


def _point_record(source: _TwoDMapSource, point: _Point) -> dict[str, object]:
    assert point.x is not None and point.quadrant is not None
    return {
        "region": source.region,
        "target": source.target,
        "feature": point.feature,
        "x": point.x,
        "x_unit": X_UNIT,
        "y": point.y,
        "y_unit": Y_UNIT,
        "quadrant": point.quadrant,
    }


def build_twodmap_capability_handlers(
    dataset: Mapping[str, Any] | None,
) -> Mapping[str, CapabilityHandler]:
    """Return handlers bound to one immutable TwoDMap dataset."""

    if dataset is None:
        raise ValueError("4象限分析の結果がありません。")
    source = _TwoDMapSource(dataset)

    def axis_summary(arguments: Mapping[str, object]):
        source.bind(arguments)
        return {
            "region": source.region,
            "target": source.target,
            "chart_name": f"{SCREEN_LABELS['twodmap'].removesuffix('分析')}の散布図",
            "x_axis": "選択地域における説明変数の標準化値",
            "x_unit": X_UNIT,
            "y_axis": f"{source.target}に対するImpact係数由来の寄与度",
            "y_unit": Y_UNIT,
            "boundary": 0.0,
        }

    def quadrant_points(arguments: Mapping[str, object]):
        source.bind(arguments)
        quadrant = str(arguments.get("quadrant") or "").strip()
        if quadrant not in QUADRANTS:
            raise ValueError(f"象限「{quadrant}」は使用できません。")
        return tuple(
            _point_record(source, point)
            for point in source.points
            if point.x is not None and point.quadrant == quadrant
        )

    def feature_position(arguments: Mapping[str, object]):
        source.bind(arguments)
        feature = str(arguments.get("feature") or "").strip()
        if not feature:
            raise ValueError("feature must not be empty")
        point = source.by_feature.get(feature)
        if point is None:
            raise ValueError(f"説明変数「{feature}」が4象限結果にありません。")
        if point.x is None or point.quadrant is None:
            raise ValueError(f"説明変数「{feature}」は標準偏差0または欠損のため位置を計算できません。")
        record = _point_record(source, point)
        record["dominant_component"] = point.dominant_component
        return record

    def clarification(_arguments: Mapping[str, object]):
        return {
            "question": "4象限分析のどの地域・目的変数・内容を確認しますか？",
            "candidates": (
                "x軸とy軸の意味",
                "指定した象限に含まれる説明変数",
                "指定した説明変数の座標と象限",
            ),
        }

    return MappingProxyType(
        {
            "get_twodmap_axis_summary": axis_summary,
            "get_twodmap_quadrant_points": quadrant_points,
            "get_twodmap_feature_position": feature_position,
            "request_twodmap_clarification": clarification,
        }
    )
