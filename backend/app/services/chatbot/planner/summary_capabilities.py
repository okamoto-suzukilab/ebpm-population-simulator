"""Read-only Summary capability handlers bound to one source-status snapshot."""

from __future__ import annotations

import sys
from collections.abc import Mapping, Sequence
from types import MappingProxyType
from typing import Any

from app.services.analysis.twodmap import build_twodmap_dataset
from app.services.chatbot.context import AnalysisSnapshot, context_version_for_snapshot
from app.services.chatbot.labels import SCREEN_LABELS
from app.services.chatbot.planner.execution import CapabilityHandler
from app.services.chatbot.planner.impact_capabilities import build_impact_capability_handlers
from app.services.chatbot.planner.overview_capabilities import build_overview_capability_handlers
from app.services.chatbot.planner.simulation_capabilities import build_simulation_capability_handlers
from app.services.chatbot.planner.simulation_change_catalog import build_simulation_change_catalog
from app.services.chatbot.planner.twodmap_capabilities import build_twodmap_capability_handlers
from app.services.chatbot.summary_sources import SummarySources


_POSITION_BY_QUADRANT = MappingProxyType({
    "強み×機会": "標準化値が平均以上・寄与度が正",
    "弱み×機会": "標準化値が平均未満・寄与度が正",
    "弱み×脅威": "標準化値が平均未満・寄与度が負",
    "強み×脅威": "標準化値が平均以上・寄与度が負",
})


_TOP_COEFFICIENT_LIMIT = 3  # Issue #74 は係数上位3件に限定し、候補を無制限に広げない。
_OPEN_QUESTION_ITEMS = MappingProxyType({
    "missing_data": "分析に必要なデータを読み込んでいないこと",
    "missing_region": "選択地域の現状を確認できていないこと",
    "missing_pca": "主成分分析を確認できていないこと",
    "missing_impact": "重回帰分析を確認できていないこと",
    "missing_target": "目的変数に対応する重回帰分析を確認できていないこと",
    "missing_cause_data": "4象限分析に必要な説明変数データを読み込んでいないこと",
    "unsupported_twodmap_target": "選択した目的変数の4象限分析を確認できていないこと",
    "missing_simulation": "シミュレーションを確認できていないこと",
    "simulation_stale": "現在のデータでシミュレーションを確認できていないこと",
    "simulation_region_mismatch": "選択地域のシミュレーションを確認できていないこと",
    "simulation_target_mismatch": "選択した目的変数のシミュレーションを確認できていないこと",
    "feature_not_simulated": "重回帰で係数が大きい説明変数のうち、シミュレーションで変えていないもの",
    "feature_missing_in_twodmap": "重回帰で係数が大きい説明変数のうち、4象限分析で位置を確認できないもの",
    "none": "未確認事項はありません",
})


def _open_question(reason_code: str, next_screen: str, feature: str | None = None) -> dict[str, object]:
    return {
        "item": _OPEN_QUESTION_ITEMS[reason_code],
        "reason_code": reason_code,
        "next_screen": next_screen,
        "next_screen_label": SCREEN_LABELS[next_screen],
        "feature": feature,
    }


def build_summary_capability_handlers(
    sources: SummarySources,
    snapshot: AnalysisSnapshot | None = None,
    simulation_result: Mapping[str, Any] | None = None,
) -> Mapping[str, CapabilityHandler]:
    """Expose statuses and combine existing read-only analysis handlers."""

    def analysis_status(arguments: Mapping[str, object]) -> tuple[dict[str, object], ...]:
        if arguments.get("region") != sources.region:
            raise ValueError("region does not match the Summary sources")
        return tuple(
            {
                "screen": item.screen,
                "screen_label": SCREEN_LABELS[item.screen],
                "status": item.status,
                "reason_code": item.reason_code,
                "region": sources.region,
                "target": sources.target,
            }
            for item in sources.statuses
        )

    def target_crosscheck(arguments: Mapping[str, object]) -> dict[str, object]:
        region = arguments.get("region")
        target = arguments.get("target")
        if region != sources.region or target != sources.target:
            raise ValueError("region or target does not match the Summary sources")

        overview_status = sources.status_of("overview").status
        impact_status = sources.status_of("impact").status
        simulation_status = sources.status_of("simulation").status
        overview: Mapping[str, object] = {}
        impact: Mapping[str, object] = {}
        simulation: Mapping[str, object] = {}

        if overview_status == "ready":
            if snapshot is None or snapshot.dataframe is None:
                raise ValueError("ready Overview source requires a dataframe snapshot")
            records = build_overview_capability_handlers(
                snapshot.dataframe,
                sheet_names=(),
                is_pca_ready=sources.status_of("pca").status == "ready",
                is_impact_ready=impact_status == "ready",
            )["get_overview_region_metric"]({"region": region, "metric": target})
            if not isinstance(records, Sequence) or len(records) > 1:
                raise ValueError("Overview returned multiple records for one target")
            if records:
                overview = records[0]

        if impact_status == "ready":
            if snapshot is None:
                raise ValueError("ready Impact source requires an analysis snapshot")
            impact = build_impact_capability_handlers(snapshot.impact_result)[
                "get_impact_target_summary"
            ]({"target": target})

        if simulation_status == "ready":
            simulation = build_simulation_capability_handlers(simulation_result)[
                "get_simulation_before_after"
            ]({"region": region, "target": target})

        return {
            "region": region,
            "target": target,
            "overview_status": overview_status,
            "overview_value_ratio": overview.get("selected_value_ratio"),
            "overview_deviation_score": overview.get("deviation_score"),
            "overview_rank": overview.get("rank"),
            "overview_region_count": overview.get("region_count"),
            "impact_status": impact_status,
            "impact_adjusted_r_squared": impact.get("adjusted_r_squared"),
            "simulation_status": simulation_status,
            "simulation_before_predicted": simulation.get("before_predicted"),
            "simulation_after": simulation.get("after"),
            "simulation_delta": simulation.get("delta"),
            "simulation_unit": simulation.get("unit"),
        }

    def feature_crosscheck(arguments: Mapping[str, object]) -> tuple[dict[str, object], ...]:
        region, target = sources.region, sources.target
        if arguments.get("region") != region or arguments.get("target") != target:
            raise ValueError("region or target does not match the Summary sources")
        limit = arguments.get("limit")
        if not isinstance(limit, int) or isinstance(limit, bool) or limit < 1:
            raise ValueError("limit must be a positive integer")
        raw_features = arguments.get("features")
        if raw_features is None:
            requested_features = None
        elif isinstance(raw_features, str):
            requested_features = (raw_features,)
        elif isinstance(raw_features, tuple) and all(isinstance(item, str) for item in raw_features):
            requested_features = raw_features
        else:
            raise ValueError("features must be a tuple of names")

        impact_status = sources.status_of("impact").status
        twodmap_status = sources.status_of("twodmap").status
        simulation_status = sources.status_of("simulation").status
        if impact_status != "ready":
            return ()
        if snapshot is None or snapshot.impact_result is None or region is None or target is None:
            raise ValueError("ready Impact source requires an analysis snapshot")

        impact_handlers = build_impact_capability_handlers(snapshot.impact_result)
        if requested_features is None:
            selected = impact_handlers["get_impact_top_coefficients"]({
                "target": target, "limit": limit,
            })
        else:
            all_coefficients = impact_handlers["get_impact_top_coefficients"]({
                "target": target, "limit": sys.maxsize,
            })
            by_feature = {item["feature"]: item for item in all_coefficients}
            selected = tuple(by_feature[name] for name in requested_features if name in by_feature)

        twodmap_handlers = None
        positioned_features: set[str] = set()
        if twodmap_status == "ready":
            if snapshot.cause_dataframe is None:
                raise ValueError("ready TwoDMap source requires cause data")
            dataset = build_twodmap_dataset(
                snapshot.impact_result, snapshot.cause_dataframe, region, snapshot.pca_result, target,
            )
            twodmap_handlers = build_twodmap_capability_handlers(dataset)
            positioned_features = {
                point["name"] for point in dataset["points"]
                if point.get("x") is not None and point.get("quadrant") is not None
            }

        changed_by_feature: dict[str, Mapping[str, object]] = {}
        if simulation_status == "ready":
            if simulation_result is None:
                raise ValueError("ready Simulation source requires a simulation result")
            simulation_handlers = build_simulation_capability_handlers(simulation_result)
            changes = simulation_handlers["get_simulation_changed_inputs"]({
                "region": region, "target": target, "simulation_change": "scope:all",
            })
            changed_by_feature = {
                item["feature"]: item for item in changes
                if item["change_type"] == "feature"
            }

        records: list[dict[str, object]] = []
        for ranked in selected:
            feature = ranked["feature"]
            detail = impact_handlers["get_impact_feature_detail"]({
                "target": target, "feature": feature,
            })
            position = None
            if twodmap_handlers is not None and feature in positioned_features:
                position = twodmap_handlers["get_twodmap_feature_position"]({
                    "region": region, "target": target, "feature": feature,
                })
            quadrant = position["quadrant"] if position is not None else None
            if quadrant is not None and quadrant not in _POSITION_BY_QUADRANT:
                raise ValueError(f"unsupported TwoDMap quadrant: {quadrant}")
            change = changed_by_feature.get(feature)
            records.append({
                "region": region,
                "target": target,
                "feature": feature,
                "impact_status": impact_status,
                "impact_coefficient": detail["coefficient"],
                "impact_rank": ranked["rank"],
                "impact_direction": detail["direction"],
                "impact_unit": detail["unit"],
                "twodmap_status": twodmap_status,
                "twodmap_position": _POSITION_BY_QUADRANT[quadrant] if quadrant else None,
                "twodmap_x": position["x"] if position else None,
                "twodmap_y": position["y"] if position else None,
                "simulation_status": simulation_status,
                "simulation_changed": change is not None if simulation_status == "ready" else None,
                "simulation_prediction_delta": change["prediction_delta"] if change else None,
                "simulation_prediction_unit": change["prediction_unit"] if change else None,
            })
        return tuple(records)

    def open_questions(arguments: Mapping[str, object]) -> tuple[dict[str, object], ...]:
        if arguments.get("region") != sources.region:
            raise ValueError("region does not match the Summary sources")
        questions = [
            _open_question(
                item.reason_code,
                "home" if item.reason_code in {"missing_data", "missing_cause_data"} else item.screen,
            )
            for item in sources.statuses
            if item.status != "ready" and item.reason_code is not None
        ]
        impact_ready = sources.status_of("impact").status == "ready"
        simulation_ready = sources.status_of("simulation").status == "ready"
        twodmap_ready = sources.status_of("twodmap").status == "ready"
        if impact_ready and (simulation_ready or twodmap_ready):
            if snapshot is None or context_version_for_snapshot(snapshot) != sources.context_version:
                raise ValueError("analysis snapshot does not match the Summary sources")
            if snapshot.impact_result is None or sources.target is None:
                raise ValueError("Impact source is unavailable")
            top = build_impact_capability_handlers(snapshot.impact_result)[
                "get_impact_top_coefficients"
            ]({"target": sources.target, "limit": _TOP_COEFFICIENT_LIMIT})
            if simulation_ready:
                if (
                    simulation_result is None
                    or simulation_result.get("context_version") != sources.context_version
                    or simulation_result.get("region") != sources.region
                    or simulation_result.get("target") != sources.target
                ):
                    raise ValueError("simulation result does not match the Summary sources")
                changed = {
                    item.canonical_name
                    for item in build_simulation_change_catalog(simulation_result).targets
                    if item.change_type == "feature"
                }
                questions.extend(
                    _open_question("feature_not_simulated", "simulation", str(item["feature"]))
                    for item in top if item["feature"] not in changed
                )
            if twodmap_ready:
                if snapshot.cause_dataframe is None:
                    raise ValueError("4象限の説明変数データがありません")
                dataset = build_twodmap_dataset(
                    snapshot.impact_result,
                    snapshot.cause_dataframe,
                    sources.region,
                    snapshot.pca_result,
                    sources.target,
                )
                position = build_twodmap_capability_handlers(dataset)[
                    "get_twodmap_feature_position"
                ]
                for item in top:
                    feature = str(item["feature"])
                    try:
                        position({"region": sources.region, "target": sources.target, "feature": feature})
                    except ValueError:
                        questions.append(_open_question("feature_missing_in_twodmap", "twodmap", feature))
        return tuple(questions) if questions else (_open_question("none", "summary"),)

    return MappingProxyType({
        "get_summary_analysis_status": analysis_status,
        "get_summary_target_crosscheck": target_crosscheck,
        "get_summary_feature_crosscheck": feature_crosscheck,
        "get_summary_open_questions": open_questions,
    })
