"""Read-only Impact capability handlers for validated operation plans."""

from __future__ import annotations

import copy
import math
from collections.abc import Mapping
from numbers import Integral, Real
from types import MappingProxyType
from typing import Any

from app.services.analysis.impact import DERIVED_COMPOSITES
from app.services.chatbot.planner.execution import CapabilityHandler


_COEFFICIENT_UNIT = "%ポイント / 標準化値1単位"
_STANDARDIZATION = "PCA入力時に標準化した説明変数の1標準偏差相当"
_COMPONENT_COEFFICIENT_KIND = "主成分の偏回帰係数"
_COMPONENT_COEFFICIENT_UNIT = "%ポイント / 主成分スコア1単位"
_TOP_GAP_REGION_COUNT = 5


def _finite_number(value: object, field_name: str) -> float:
    if not isinstance(value, Real) or isinstance(value, bool):
        raise ValueError(f"{field_name} must be a number")
    number = float(value)
    if not math.isfinite(number):
        raise ValueError(f"{field_name} must be finite")
    return number


def _positive_integer(value: object, field_name: str) -> int:
    if not isinstance(value, Integral) or isinstance(value, bool) or int(value) < 1:
        raise ValueError(f"{field_name} must be a positive integer")
    return int(value)


class _ImpactTarget:
    __slots__ = ("adjusted_r_squared", "coefficients", "target_type")

    def __init__(
        self,
        *,
        target_type: str,
        coefficients: tuple[tuple[str, float], ...],
        adjusted_r_squared: float | None,
    ) -> None:
        self.target_type = target_type
        self.coefficients = coefficients
        self.adjusted_r_squared = adjusted_r_squared


class _ImpactCapabilitySource:
    """Validated immutable copy of the Impact values exposed to handlers."""

    __slots__ = ("n_components", "targets")

    def __init__(self, impact_result: Mapping[str, Any]) -> None:
        result = copy.deepcopy(dict(impact_result))
        self.n_components = _positive_integer(result.get("n_components"), "n_components")
        raw_targets = result.get("targets")
        raw_derived = result.get("derived_contributions")
        if not isinstance(raw_targets, Mapping) or not isinstance(raw_derived, Mapping):
            raise ValueError("Impact result is missing target data")

        targets: dict[str, _ImpactTarget] = {}
        for raw_name, raw_block in raw_targets.items():
            name = str(raw_name).strip()
            if not name or not isinstance(raw_block, Mapping):
                raise ValueError("Impact targets must be non-empty mappings")
            targets[name] = self._target_from_contributions(
                name,
                raw_block.get("contributions"),
                target_type="base",
                adjusted_r_squared=raw_block.get("adj_r_squared"),
            )
        for raw_name, raw_contributions in raw_derived.items():
            name = str(raw_name).strip()
            if not name:
                raise ValueError("Impact derived targets must not be empty")
            targets[name] = self._target_from_contributions(
                name,
                raw_contributions,
                target_type="derived",
                adjusted_r_squared=None,
            )
        if not targets:
            raise ValueError("Impact result has no targets")
        self.targets = MappingProxyType(targets)

    @staticmethod
    def _target_from_contributions(
        target: str,
        value: object,
        *,
        target_type: str,
        adjusted_r_squared: object,
    ) -> _ImpactTarget:
        if not isinstance(value, Mapping):
            raise ValueError(f"Impact target '{target}' has no contributions")
        labels = value.get("labels")
        values = value.get("values")
        if (
            not isinstance(labels, (list, tuple))
            or not isinstance(values, (list, tuple))
            or not labels
            or len(labels) != len(values)
        ):
            raise ValueError(f"Impact target '{target}' has invalid contributions")
        feature_names = tuple(str(item).strip() for item in labels)
        if any(not item for item in feature_names) or len(feature_names) != len(set(feature_names)):
            raise ValueError("Impact feature names must be non-empty and unique")
        coefficients = tuple(
            (feature, _finite_number(coefficient, "coefficient"))
            for feature, coefficient in zip(feature_names, values)
        )
        adjusted = None
        if isinstance(adjusted_r_squared, Real) and not isinstance(adjusted_r_squared, bool):
            candidate = float(adjusted_r_squared)
            adjusted = candidate if math.isfinite(candidate) else None
        return _ImpactTarget(
            target_type=target_type,
            coefficients=coefficients,
            adjusted_r_squared=adjusted,
        )

    def target(self, arguments: Mapping[str, object]) -> tuple[str, _ImpactTarget]:
        target = str(arguments.get("target") or "").strip()
        if not target:
            raise ValueError("target must not be empty")
        try:
            return target, self.targets[target]
        except KeyError as exc:
            raise ValueError(f"目的変数「{target}」がImpact結果に見つかりません。") from exc


def _direction(coefficient: float) -> str:
    if coefficient > 0:
        return "positive"
    if coefficient < 0:
        return "negative"
    return "zero"


def _optional_finite_number(value: object) -> float | None:
    if not isinstance(value, Real) or isinstance(value, bool):
        return None
    number = float(value)
    return number if math.isfinite(number) else None


def _pc_coefficients(targets: Mapping[str, Any], target: str) -> dict[str, float]:
    block = targets.get(target)
    if not isinstance(block, Mapping) or not isinstance(block.get("coefficients"), Mapping):
        raise ValueError(f"目的変数「{target}」の主成分の係数がImpact結果にありません。")
    return {
        str(name): _finite_number(value, "coefficient")
        for name, value in block["coefficients"].items()
        if str(name) != "const"
    }


def build_component_coefficient_records(
    impact_result: Mapping[str, Any],
    target: str,
) -> tuple[dict[str, object], ...]:
    """Return the rows of the Impact screen's 「主成分の偏回帰係数」 chart for one target."""

    targets = impact_result.get("targets")
    if not isinstance(targets, Mapping):
        raise ValueError("Impact result is missing target data")
    labels = impact_result.get("pc_labels")
    labels = labels if isinstance(labels, Mapping) else {}
    std_errors: Mapping[str, object] = {}
    p_values: Mapping[str, object] = {}
    if target in targets:
        target_type = "base"
        coefficients = _pc_coefficients(targets, target)
        block = targets[target]
        std_errors = block.get("std_err") if isinstance(block.get("std_err"), Mapping) else {}
        p_values = block.get("p_values") if isinstance(block.get("p_values"), Mapping) else {}
    elif target in DERIVED_COMPOSITES and all(key in targets for key in DERIVED_COMPOSITES[target][0]):
        # 画面と同じく、合成の目的変数は構成する目的変数の係数を符号付きで足す。
        target_type = "derived"
        keys, signs = DERIVED_COMPOSITES[target]
        coefficients = {}
        for key, sign in zip(keys, signs):
            for name, value in _pc_coefficients(targets, key).items():
                coefficients[name] = coefficients.get(name, 0.0) + sign * value
    else:
        raise ValueError(f"目的変数「{target}」がImpact結果に見つかりません。")
    if not coefficients:
        raise ValueError(f"目的変数「{target}」の主成分の係数がImpact結果にありません。")

    records = []
    for name, coefficient in coefficients.items():
        label = labels.get(name)
        records.append({
            "target": target,
            "target_type": target_type,
            "component": name,
            "label": str(label).strip() if label and str(label).strip() else None,
            "coefficient_kind": _COMPONENT_COEFFICIENT_KIND,
            "coefficient": coefficient,
            "unit": _COMPONENT_COEFFICIENT_UNIT,
            "std_err": _optional_finite_number(std_errors.get(name)),
            "p_value": _optional_finite_number(p_values.get(name)),
            "direction": _direction(coefficient),
        })
    return tuple(records)


def build_fit_gap_record(
    impact_result: Mapping[str, Any],
    target: str,
    region: str | None = None,
    *,
    top_count: int = _TOP_GAP_REGION_COUNT,
) -> dict[str, object]:
    """Return the Impact screen's 「理想と現実のギャップ」 values in percent, gap = actual − predicted."""

    fit_data = impact_result.get("fit_data")
    points = fit_data.get(target) if isinstance(fit_data, Mapping) else None
    if not isinstance(points, (list, tuple)) or not points:
        raise ValueError(f"目的変数「{target}」の実測値と推定値がImpact結果にありません。")
    rows = []
    for point in points:
        if not isinstance(point, Mapping):
            raise ValueError("fit_data must contain mappings")
        actual = _finite_number(point.get("actual"), "actual")
        predicted = _finite_number(point.get("predicted"), "predicted")
        rows.append({
            "region": str(point.get("region")),
            "actual_percent": actual,
            "predicted_percent": predicted,
            "gap_percent_point": actual - predicted,
        })
    ranked = sorted(rows, key=lambda row: abs(row["gap_percent_point"]), reverse=True)
    for rank, row in enumerate(ranked, start=1):
        row["gap_rank"] = rank

    selected: dict[str, object] | None = None
    if region is not None:
        selected = next((row for row in rows if row["region"] == region), None)
        if selected is None:
            raise ValueError(f"地域「{region}」が目的変数「{target}」の実測値と推定値に見つかりません。")
    return {
        "target": target,
        "region": region,
        "actual_percent": selected["actual_percent"] if selected else None,
        "predicted_percent": selected["predicted_percent"] if selected else None,
        "gap_percent_point": selected["gap_percent_point"] if selected else None,
        "gap_rank": selected["gap_rank"] if selected else None,
        "region_count": len(rows),
        "top_gap_regions": tuple(dict(row) for row in ranked[:top_count]),
    }


def build_impact_capability_handlers(
    impact_result: Mapping[str, Any] | None,
) -> Mapping[str, CapabilityHandler]:
    """Return handlers bound to a defensive copy of one Impact result."""

    if impact_result is None:
        raise ValueError("Impact分析の結果がありません。先に重回帰分析を実行してください。")
    source = _ImpactCapabilitySource(impact_result)
    # 主成分の係数とギャップは既存の検証済みコピーに含まれないため、別のコピーから読む。
    raw_result = MappingProxyType(copy.deepcopy(dict(impact_result)))

    def target_summary(arguments: Mapping[str, object]):
        target, data = source.target(arguments)
        return {
            "target": target,
            "target_type": data.target_type,
            "adjusted_r_squared": data.adjusted_r_squared,
            "n_components": source.n_components,
            "coefficient_unit": _COEFFICIENT_UNIT,
            "standardization": _STANDARDIZATION,
        }

    def top_coefficients(arguments: Mapping[str, object]):
        target, data = source.target(arguments)
        limit = _positive_integer(arguments.get("limit"), "limit")
        ranked = sorted(
            data.coefficients,
            key=lambda item: abs(item[1]),
            reverse=True,
        )[:limit]
        return tuple(
            {
                "target": target,
                "feature": feature,
                "coefficient": coefficient,
                "unit": _COEFFICIENT_UNIT,
                "standardization": _STANDARDIZATION,
                "rank": rank,
            }
            for rank, (feature, coefficient) in enumerate(ranked, start=1)
        )

    def feature_detail(arguments: Mapping[str, object]):
        target, data = source.target(arguments)
        feature = str(arguments.get("feature") or "").strip()
        if not feature:
            raise ValueError("feature must not be empty")
        by_feature = dict(data.coefficients)
        if feature not in by_feature:
            raise ValueError(f"説明変数「{feature}」が目的変数「{target}」に見つかりません。")
        coefficient = by_feature[feature]
        return {
            "target": target,
            "feature": feature,
            "coefficient": coefficient,
            "unit": _COEFFICIENT_UNIT,
            "standardization": _STANDARDIZATION,
            "direction": _direction(coefficient),
        }

    def component_coefficients(arguments: Mapping[str, object]):
        target = str(arguments.get("target") or "").strip()
        if not target:
            raise ValueError("target must not be empty")
        return build_component_coefficient_records(raw_result, target)

    def fit_gap(arguments: Mapping[str, object]):
        target = str(arguments.get("target") or "").strip()
        if not target:
            raise ValueError("target must not be empty")
        region = str(arguments.get("region") or "").strip() or None
        return build_fit_gap_record(raw_result, target, region)

    def clarification(_arguments: Mapping[str, object]):
        return {
            "question": "重回帰分析結果のどの目的変数・内容を確認しますか？",
            "candidates": (
                "選択中の目的変数の概要",
                "係数の絶対値が大きい説明変数",
                "指定した説明変数の係数と符号",
            ),
        }

    return MappingProxyType(
        {
            "get_impact_target_summary": target_summary,
            "get_impact_top_coefficients": top_coefficients,
            "get_impact_feature_detail": feature_detail,
            "get_impact_component_coefficients": component_coefficients,
            "get_impact_fit_gap": fit_gap,
            "request_impact_clarification": clarification,
        }
    )
