"""Resolve which analysis sources can be used by a Summary screen."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

from app.services.analysis.region_column import find_region_column
from app.services.analysis.twodmap import TWODMAP_TARGETS
from app.services.chatbot.context import AnalysisSnapshot, context_version_for_snapshot

SCREENS = ("overview", "pca", "impact", "twodmap", "simulation")


@dataclass(frozen=True, slots=True)
class ScreenSourceStatus:
    screen: str
    status: str
    reason_code: str | None


@dataclass(frozen=True, slots=True)
class SummarySources:
    region: str | None
    target: str | None
    context_version: str
    statuses: tuple[ScreenSourceStatus, ...]

    def status_of(self, screen: str) -> ScreenSourceStatus:
        for source in self.statuses:
            if source.screen == screen:
                return source
        raise ValueError(f"unsupported screen: {screen}")


def resolve_summary_target(ui_target: str | None, impact_result: Mapping[str, Any] | None) -> str | None:
    """Accept only targets supplied by Impact, preferring the UI selection."""
    targets = impact_result.get("targets") if isinstance(impact_result, Mapping) else None
    if not isinstance(targets, Mapping):
        return None
    if ui_target is not None and ui_target in targets:
        return ui_target
    if "人口増減率" in targets:
        return "人口増減率"
    return None


def build_summary_sources(
    snapshot: AnalysisSnapshot,
    simulation_result: Mapping[str, Any] | None,
    *,
    region: str | None,
    target: str | None,
) -> SummarySources:
    """Classify each screen from one captured analysis state."""
    version = context_version_for_snapshot(snapshot)
    resolved_target = resolve_summary_target(target, snapshot.impact_result)

    if snapshot.dataframe is None:
        overview = ScreenSourceStatus("overview", "missing", "missing_data")
    else:
        region_column = find_region_column(snapshot.dataframe, required=False)
        region_exists = region_column is not None and region in snapshot.dataframe[region_column].values
        overview = ScreenSourceStatus("overview", "ready", None) if region_exists else ScreenSourceStatus(
            "overview", "missing", "missing_region"
        )

    pca = ScreenSourceStatus("pca", "ready", None) if snapshot.pca_result is not None else ScreenSourceStatus(
        "pca", "missing", "missing_pca"
    )

    if snapshot.impact_result is None:
        impact = ScreenSourceStatus("impact", "missing", "missing_impact")
    elif resolved_target is None:
        impact = ScreenSourceStatus("impact", "missing", "missing_target")
    else:
        impact = ScreenSourceStatus("impact", "ready", None)

    if impact.status != "ready":
        twodmap = ScreenSourceStatus("twodmap", impact.status, impact.reason_code)
    elif snapshot.cause_dataframe is None:
        twodmap = ScreenSourceStatus("twodmap", "missing", "missing_cause_data")
    elif resolved_target not in TWODMAP_TARGETS:
        twodmap = ScreenSourceStatus("twodmap", "missing", "unsupported_twodmap_target")
    else:
        twodmap = ScreenSourceStatus("twodmap", "ready", None)

    if simulation_result is None:
        simulation = ScreenSourceStatus("simulation", "missing", "missing_simulation")
    elif simulation_result.get("context_version") != version:
        simulation = ScreenSourceStatus("simulation", "stale", "simulation_stale")
    elif simulation_result.get("region") != region:
        simulation = ScreenSourceStatus("simulation", "mismatch", "simulation_region_mismatch")
    elif simulation_result.get("target") != resolved_target:
        simulation = ScreenSourceStatus("simulation", "mismatch", "simulation_target_mismatch")
    else:
        simulation = ScreenSourceStatus("simulation", "ready", None)

    return SummarySources(region, resolved_target, version, (overview, pca, impact, twodmap, simulation))
