"""Read-only PCA capability handlers for validated operation plans."""

from __future__ import annotations

import copy
import math
from collections.abc import Mapping
from numbers import Integral, Real
from types import MappingProxyType
from typing import Any

from app.services.analysis.pca import compute_pc_deviation_scores
from app.services.chatbot.planner.capabilities import DEFAULT_CAPABILITY_REGISTRY
from app.services.chatbot.planner.execution import CapabilityHandler
from app.services.chatbot.planner.pca_knowledge import resolve_pca_knowledge


def _finite_number(value: object, field_name: str) -> float:
    if not isinstance(value, Real) or isinstance(value, bool):
        raise ValueError(f"{field_name} must contain numbers")
    result = float(value)
    if not math.isfinite(result):
        raise ValueError(f"{field_name} must contain finite numbers")
    return result


def _positive_integer(value: object, field_name: str) -> int:
    if not isinstance(value, Integral) or isinstance(value, bool) or int(value) < 1:
        raise ValueError(f"{field_name} must be a positive integer")
    return int(value)


def _component_label(labels: Mapping[str, str], component: int) -> str:
    pc_name = f"PC{component}"
    for key in (pc_name, str(component), str(component - 1)):
        label = labels.get(key)
        if label and str(label).strip():
            return str(label).strip()
    return pc_name


class _PcaCapabilitySource:
    """Validated immutable copy of the PCA values exposed to handlers."""

    __slots__ = (
        "regions",
        "scores",
        "columns",
        "components",
        "ratios",
        "cumulative",
        "n_samples",
        "n_features",
        "selected_count",
        "labels",
    )

    def __init__(
        self,
        pca_result: Mapping[str, Any],
        selected_count: int | None,
        labels: Mapping[str, str] | None,
    ) -> None:
        result = copy.deepcopy(dict(pca_result))
        self.regions = tuple(str(item).strip() for item in result.get("regions") or ())
        self.columns = tuple(str(item) for item in result.get("columns") or ())
        self.scores = tuple(
            tuple(_finite_number(value, "scores") for value in row)
            for row in (result.get("scores") or ())
        )
        self.components = tuple(
            tuple(_finite_number(value, "components") for value in row)
            for row in (result.get("components") or ())
        )
        self.ratios = tuple(
            _finite_number(value, "explained_variance_ratio")
            for value in (result.get("explained_variance_ratio") or ())
        )
        raw_cumulative = result.get("cumulative_explained_variance") or ()
        self.cumulative = tuple(
            _finite_number(value, "cumulative_explained_variance")
            for value in raw_cumulative
        )
        if not self.cumulative and self.ratios:
            total = 0.0
            cumulative: list[float] = []
            for ratio in self.ratios:
                total += ratio
                cumulative.append(total)
            self.cumulative = tuple(cumulative)

        if not self.regions or not self.columns or not self.scores or not self.components or not self.ratios:
            raise ValueError("PCA result is missing required data")
        if len(self.regions) != len(self.scores):
            raise ValueError("PCA regions and scores must have the same length")
        if len(self.components) != len(self.ratios) or len(self.cumulative) != len(self.ratios):
            raise ValueError("PCA component metadata must have the same length")
        if any(current < previous for previous, current in zip(self.cumulative, self.cumulative[1:])):
            raise ValueError("PCA cumulative explained variance must be non-decreasing")
        if self.cumulative[-1] < 0.8:
            raise ValueError("PCA cumulative explained variance must reach 0.8")
        if any(len(row) != len(self.ratios) for row in self.scores):
            raise ValueError("PCA scores and component metadata must have the same length")
        if any(len(row) != len(self.columns) for row in self.components):
            raise ValueError("PCA components and columns must have matching lengths")

        raw_samples = result.get("n_samples", len(self.regions))
        raw_features = result.get("n_features", len(self.columns))
        self.n_samples = _positive_integer(raw_samples, "n_samples")
        self.n_features = _positive_integer(raw_features, "n_features")
        if self.n_samples != len(self.regions) or self.n_features != len(self.columns):
            raise ValueError("PCA sample or feature counts do not match the result data")

        count = len(self.ratios) if selected_count is None else _positive_integer(selected_count, "selected_count")
        if count > len(self.ratios):
            raise ValueError("selected_count exceeds the number of PCA components")
        self.selected_count = count
        self.labels = MappingProxyType(copy.deepcopy(dict(labels or {})))

    def component_index(self, arguments: Mapping[str, object]) -> tuple[int, int]:
        component = _positive_integer(arguments.get("component"), "component")
        if component > self.selected_count:
            raise ValueError("component exceeds selected_count")
        return component, component - 1

    def component_indices(self, arguments: Mapping[str, object]) -> tuple[tuple[int, int], ...]:
        value = arguments.get("component")
        raw_components = value if isinstance(value, tuple) else (value,)
        components = tuple(_positive_integer(item, "component") for item in raw_components)
        if len(components) != len(set(components)):
            raise ValueError("components must be unique")
        if any(component > self.selected_count for component in components):
            raise ValueError("component exceeds selected_count")
        return tuple((component, component - 1) for component in components)


def _threshold_count(cumulative: tuple[float, ...], threshold: float) -> int:
    for index, value in enumerate(cumulative, start=1):
        if value >= threshold:
            return index
    return len(cumulative)


def build_pca_capability_handlers(
    pca_result: Mapping[str, Any] | None,
    *,
    selected_count: int | None = None,
    labels: Mapping[str, str] | None = None,
) -> Mapping[str, CapabilityHandler]:
    """Return handlers bound to a defensive copy of one PCA result."""

    if pca_result is None:
        raise ValueError("PCAの結果がありません。先にPCAを実行してください。")
    source = _PcaCapabilitySource(pca_result, selected_count, labels)

    def screen_summary(_arguments: Mapping[str, object]):
        capability = DEFAULT_CAPABILITY_REGISTRY.get("get_pca_screen_summary")
        assert capability is not None
        return {
            "n_samples": source.n_samples,
            "n_features": source.n_features,
            "n_components": source.selected_count,
            "cautions": capability.limitations,
        }

    def interpretation_guidance(arguments: Mapping[str, object]):
        aspects = tuple(arguments.get("aspects") or ())
        return resolve_pca_knowledge(aspects).to_record()

    def component_details(arguments: Mapping[str, object]):
        records = tuple(
            {
                "component": component,
                "label": _component_label(source.labels, component),
                "variance_ratio": source.ratios[index],
                "cumulative_variance": source.cumulative[index],
            }
            for component, index in source.component_indices(arguments)
        )
        return records[0] if len(records) == 1 else records

    def top_features(arguments: Mapping[str, object]):
        _component, index = source.component_index(arguments)
        limit = _positive_integer(arguments.get("limit"), "limit")
        ranked = sorted(
            zip(source.columns, source.components[index]),
            # A large negative loading characterises a component just as much
            # as a large positive loading.  Preserve the signed value in the
            # output, but rank features by loading magnitude.
            key=lambda item: abs(item[1]),
            reverse=True,
        )[:limit]
        return tuple(
            {
                "feature": feature,
                "mixing_ratio": mixing_ratio,
                "rank": rank,
            }
            for rank, (feature, mixing_ratio) in enumerate(ranked, start=1)
        )

    def region_scores(arguments: Mapping[str, object]):
        component, _index = source.component_index(arguments)
        region = str(arguments.get("region") or "").strip()
        if not region:
            raise ValueError("region must not be empty")
        if region not in source.regions:
            raise ValueError(f"地域 '{region}' がPCAの結果に見つかりません。")
        deviation = compute_pc_deviation_scores(
            [list(row) for row in source.scores],
            list(source.regions),
            component,
        )
        region_index = deviation["regions"].index(region)
        return {
            "region": region,
            "component": component,
            "deviation_score": deviation["deviation_scores"][region_index][component - 1],
        }

    def component_count_guidance(_arguments: Mapping[str, object]):
        return {
            "selected_count": source.selected_count,
            "threshold_70_count": _threshold_count(source.cumulative, 0.7),
            "threshold_80_count": _threshold_count(source.cumulative, 0.8),
        }

    def next_step_guidance(_arguments: Mapping[str, object]):
        return {
            "next_screen": "impact",
            "reason": "PCAで得た主成分スコアと目的変数の関係を重回帰分析で確認するため。",
            "prerequisites": ("PCA結果", "分析する目的変数"),
        }

    def clarification(_arguments: Mapping[str, object]):
        return {
            "question": "PCA結果のどの内容を確認しますか？",
            "candidates": (
                "主成分の寄与率と意味",
                "混合比率が大きい特徴量",
                "選択地域の主成分偏差値",
            ),
        }

    return MappingProxyType(
        {
            "get_pca_screen_summary": screen_summary,
            "get_pca_interpretation_guidance": interpretation_guidance,
            "get_pca_component_details": component_details,
            "get_pca_top_features": top_features,
            "get_pca_region_scores": region_scores,
            "get_pca_component_count_guidance": component_count_guidance,
            "get_pca_next_step_guidance": next_step_guidance,
            "request_pca_clarification": clarification,
        }
    )
