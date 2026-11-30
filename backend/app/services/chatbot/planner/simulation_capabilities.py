"""Read-only Simulation capability handlers for one stored what-if result."""

from __future__ import annotations

import copy
import math
import re
from collections.abc import Mapping, Sequence
from numbers import Real
from types import MappingProxyType
from typing import Any

from app.services.chatbot.planner.execution import CapabilityHandler
from app.services.chatbot.planner.simulation_change_catalog import ALL_CHANGES


PREDICTION_TYPE = "回帰モデルによるwhat-if予測"
_PC_RE = re.compile(r"PC\s*([1-9]\d*)", re.IGNORECASE)


def _finite(value: object, field: str) -> float:
    if not isinstance(value, Real) or isinstance(value, bool):
        raise ValueError(f"{field} must be a number")
    number = float(value)
    if not math.isfinite(number):
        raise ValueError(f"{field} must be finite")
    return number


def _optional_finite(value: object, field: str) -> float | None:
    if value is None:
        return None
    return _finite(value, field)


def _required_text(value: object, field: str) -> str:
    text = str(value or "").strip()
    if not text:
        raise ValueError(f"{field} must not be empty")
    return text


def _records(value: object, field: str) -> tuple[Mapping[str, Any], ...]:
    if value is None:
        return ()
    if not isinstance(value, Sequence) or isinstance(value, (str, bytes, bytearray)):
        raise ValueError(f"{field} must be a sequence")
    records = tuple(value)
    if not all(isinstance(item, Mapping) for item in records):
        raise ValueError(f"{field} must contain mappings")
    return records  # type: ignore[return-value]


def _direction(value: float) -> str:
    if value > 0:
        return "increase"
    if value < 0:
        return "decrease"
    return "unchanged"


class _SimulationSource:
    """Validated immutable values exposed by Simulation capabilities."""

    __slots__ = (
        "actual",
        "after",
        "before",
        "context_version",
        "delta",
        "pc_effects",
        "region",
        "target",
        "unit",
        "variable_effects",
    )

    def __init__(self, simulation_result: Mapping[str, Any]) -> None:
        result = copy.deepcopy(dict(simulation_result))
        self.region = _required_text(result.get("region"), "region")
        self.target = _required_text(result.get("target"), "target")
        self.unit = _required_text(result.get("unit"), "unit")
        self.context_version = _required_text(
            result.get("context_version"), "context_version"
        )
        baseline = result.get("baseline")
        if not isinstance(baseline, Mapping):
            raise ValueError("baseline must be a mapping")
        self.before = _finite(baseline.get("predicted"), "baseline.predicted")
        self.actual = _finite(baseline.get("actual"), "baseline.actual")
        self.after = _finite(result.get("after"), "after")
        self.delta = _finite(result.get("delta"), "delta")
        if not math.isclose(
            self.after - self.before,
            self.delta,
            rel_tol=1e-9,
            abs_tol=1e-12,
        ):
            raise ValueError("after must equal baseline.predicted plus delta")

        self.variable_effects = _records(result.get("variable_effects", ()), "variable_effects")
        self.pc_effects = _records(result.get("pc_effects", ()), "pc_effects")
        effect_total = sum(
            _finite(item.get("target_delta"), f"{name}.target_delta")
            for name, records in (
                ("variable_effects", self.variable_effects),
                ("pc_effects", self.pc_effects),
            )
            for item in records
        )
        if not math.isclose(effect_total, self.delta, rel_tol=1e-9, abs_tol=1e-12):
            raise ValueError("delta must equal the sum of effect target_delta values")

    def bind(self, arguments: Mapping[str, object]) -> None:
        region = str(arguments.get("region") or "").strip()
        target = str(arguments.get("target") or "").strip()
        if region != self.region:
            raise ValueError(f"地域「{region}」がシミュレーション結果と一致しません。")
        if target != self.target:
            raise ValueError(f"目的変数「{target}」がシミュレーション結果と一致しません。")

    def changed_input_records(self) -> tuple[dict[str, object], ...]:
        records: list[dict[str, object]] = []
        for index, effect in enumerate(self.variable_effects):
            feature = _required_text(effect.get("name"), f"variable_effects[{index}].name")
            mode = _required_text(effect.get("mode"), f"variable_effects[{index}].mode")
            if mode not in {"percent", "absolute"}:
                raise ValueError(f"variable_effects[{index}].mode is invalid")
            requested_change = (
                _finite(effect.get("change_rate"), f"variable_effects[{index}].change_rate")
                if mode == "percent"
                else _finite(effect.get("value_delta"), f"variable_effects[{index}].value_delta")
            )
            raw_unit = effect.get("unit")
            value_unit = str(raw_unit).strip() if isinstance(raw_unit, str) and raw_unit.strip() else None
            contribution = _optional_finite(
                effect.get("contribution"), f"variable_effects[{index}].contribution"
            )
            prediction_delta = _finite(
                effect.get("target_delta"), f"variable_effects[{index}].target_delta"
            )
            standardized_delta = _optional_finite(
                effect.get("standardized_delta"),
                f"variable_effects[{index}].standardized_delta",
            )
            if standardized_delta is None and contribution not in {None, 0.0}:
                standardized_delta = prediction_delta / contribution
            records.append({
                "region": self.region,
                "target": self.target,
                "change_type": "feature",
                "feature": feature,
                "component": None,
                "label": feature,
                "mode": mode,
                "requested_change": requested_change,
                "requested_change_unit": "%" if mode == "percent" else "元データ単位",
                "value_before": _finite(effect.get("value_before"), f"variable_effects[{index}].value_before"),
                "value_after": _finite(effect.get("value_after"), f"variable_effects[{index}].value_after"),
                "value_unit": value_unit,
                "model_coefficient": contribution,
                "model_input_delta": standardized_delta,
                "model_input_scale": "標準化値",
                "reference_mean": _optional_finite(
                    effect.get("region_mean"), f"variable_effects[{index}].region_mean"
                ),
                "share_of_total": _optional_finite(
                    effect.get("share_of_total"), f"variable_effects[{index}].share_of_total"
                ),
                "prediction_delta": prediction_delta,
                "prediction_unit": self.unit,
            })

        for index, effect in enumerate(self.pc_effects):
            pc = _required_text(effect.get("pc"), f"pc_effects[{index}].pc")
            match = _PC_RE.fullmatch(pc)
            if match is None:
                raise ValueError(f"pc_effects[{index}].pc is invalid")
            mode = _required_text(effect.get("mode"), f"pc_effects[{index}].mode")
            if mode not in {"deviation", "percent"}:
                raise ValueError(f"pc_effects[{index}].mode is invalid")
            raw_label = effect.get("label")
            label = str(raw_label).strip() if isinstance(raw_label, str) and raw_label.strip() else pc
            records.append({
                "region": self.region,
                "target": self.target,
                "change_type": "component",
                "feature": None,
                "component": int(match.group(1)),
                "label": label,
                "mode": mode,
                "requested_change": _finite(effect.get("value"), f"pc_effects[{index}].value"),
                "requested_change_unit": "偏差値" if mode == "deviation" else "%",
                "value_before": None,
                "value_after": None,
                "value_unit": None,
                "model_coefficient": _optional_finite(
                    effect.get("coefficient"), f"pc_effects[{index}].coefficient"
                ),
                "model_input_delta": _optional_finite(
                    effect.get("delta_score"), f"pc_effects[{index}].delta_score"
                ),
                "model_input_scale": "主成分得点",
                "reference_mean": None,
                "share_of_total": _optional_finite(
                    effect.get("share_of_total"), f"pc_effects[{index}].share_of_total"
                ),
                "prediction_delta": _finite(effect.get("target_delta"), f"pc_effects[{index}].target_delta"),
                "prediction_unit": self.unit,
            })
        return tuple(records)

    def select_changed_inputs(self, scope: object) -> tuple[dict[str, object], ...]:
        if isinstance(scope, str):
            change_ids = (scope,)
        elif isinstance(scope, Sequence) and not isinstance(scope, (bytes, bytearray)):
            change_ids = tuple(scope)
        else:
            change_ids = ()
        if not change_ids or not all(isinstance(item, str) and item for item in change_ids):
            raise ValueError("simulation_change must contain non-empty string IDs")
        if len(change_ids) != len(set(change_ids)):
            raise ValueError("simulation_change IDs must be unique")
        if ALL_CHANGES in change_ids and len(change_ids) != 1:
            raise ValueError("scope:all cannot be combined with individual change IDs")

        records = self.changed_input_records()
        if change_ids == (ALL_CHANGES,):
            return records
        by_id = {self._change_id_for_record(record): record for record in records}
        unknown = tuple(change_id for change_id in change_ids if change_id not in by_id)
        if unknown:
            raise ValueError(f"unknown simulation_change IDs: {', '.join(unknown)}")
        selected = set(change_ids)
        return tuple(record for record in records if self._change_id_for_record(record) in selected)

    @staticmethod
    def _change_id_for_record(record: Mapping[str, object]) -> str:
        if record.get("change_type") == "feature":
            return f"feature:{record.get('feature')}"
        return f"component:{record.get('component')}"


def build_simulation_capability_handlers(
    simulation_result: Mapping[str, Any] | None,
    impact_result: Mapping[str, Any] | None = None,
) -> Mapping[str, CapabilityHandler]:
    """Return handlers bound to a defensive copy of one Simulation result."""

    if simulation_result is None:
        raise ValueError("シミュレーション結果がありません。先に試算を実行してください。")
    source = _SimulationSource(simulation_result)
    impact_source = copy.deepcopy(dict(impact_result)) if isinstance(impact_result, Mapping) else None

    def next_inputs(arguments: Mapping[str, object]):
        source.bind(arguments)
        if not isinstance(impact_source, Mapping):
            raise ValueError("Impact分析の結果がありません。先に重回帰分析を実行してください。")
        targets = impact_source.get("targets")
        derived = impact_source.get("derived_contributions")
        contributions: object = None
        if isinstance(targets, Mapping) and isinstance(targets.get(source.target), Mapping):
            contributions = targets[source.target].get("contributions")
        elif isinstance(derived, Mapping):
            contributions = derived.get(source.target)
        if not isinstance(contributions, Mapping):
            raise ValueError(f"目的変数「{source.target}」のImpact係数がありません。")
        labels = contributions.get("labels")
        values = contributions.get("values")
        if (
            not isinstance(labels, Sequence)
            or isinstance(labels, (str, bytes, bytearray))
            or not isinstance(values, Sequence)
            or isinstance(values, (str, bytes, bytearray))
            or not labels
            or len(labels) != len(values)
        ):
            raise ValueError("Impact係数の形式が不正です。")
        feature_names = tuple(_required_text(feature, "feature") for feature in labels)
        if len(feature_names) != len(set(feature_names)):
            raise ValueError("Impact説明変数名は重複できません。")
        coefficients = tuple(
            (feature, _finite(value, "coefficient"))
            for feature, value in zip(feature_names, values)
        )
        changed = {
            str(record["feature"])
            for record in source.changed_input_records()
            if record.get("change_type") == "feature"
        }
        ranked = sorted(coefficients, key=lambda item: abs(item[1]), reverse=True)[:10]
        return tuple({
            "region": source.region,
            "target": source.target,
            "feature": feature,
            "coefficient": coefficient,
            "unit": "%ポイント / 標準化値1単位",
            "standardization": "PCA入力時に標準化した説明変数の1標準偏差相当",
            "already_changed": feature in changed,
            "rank": rank,
        } for rank, (feature, coefficient) in enumerate(ranked, start=1))

    def before_after(arguments: Mapping[str, object]):
        source.bind(arguments)
        return {
            "region": source.region,
            "target": source.target,
            "before_predicted": source.before,
            "before_actual": source.actual,
            "after": source.after,
            "delta": source.delta,
            "unit": source.unit,
            "prediction_type": PREDICTION_TYPE,
        }

    def changed_inputs(arguments: Mapping[str, object]):
        source.bind(arguments)
        return source.select_changed_inputs(arguments.get("simulation_change"))

    def prediction_delta(arguments: Mapping[str, object]):
        source.bind(arguments)
        return {
            "region": source.region,
            "target": source.target,
            "delta": source.delta,
            "unit": source.unit,
            "direction": _direction(source.delta),
            "prediction_type": PREDICTION_TYPE,
        }

    def clarification(_arguments: Mapping[str, object]):
        return {
            "question": "シミュレーション結果のどの内容を確認しますか？",
            "candidates": (
                "変更前と変更後の予測値",
                "変更した説明変数・主成分",
                "目的変数の予測変化量と注意点",
            ),
        }

    return MappingProxyType({
        "get_simulation_before_after": before_after,
        "get_simulation_changed_inputs": changed_inputs,
        "get_simulation_prediction_delta": prediction_delta,
        "request_simulation_clarification": clarification,
        "recommend_simulation_next_inputs": next_inputs,
    })
