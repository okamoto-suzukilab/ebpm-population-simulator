"""A small, read-only description of the state available to the agent."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from app.services.chatbot.context import AnalysisSnapshot, context_version_for_snapshot
from app.services.chatbot.labels import SCREEN_LABELS


def describe_analysis_state(
    snapshot: AnalysisSnapshot,
    ui_context: Mapping[str, Any],
    simulation_result: Mapping[str, Any] | None,
) -> dict[str, object]:
    screen = str(ui_context.get("screen") or "").lower()
    region = ui_context.get("region")
    target = ui_context.get("target")
    simulation_current = bool(
        simulation_result is not None
        and simulation_result.get("context_version") == context_version_for_snapshot(snapshot)
    )
    return {
        "screen": screen,
        "screen_label": SCREEN_LABELS.get(screen, "不明"),
        "region": region if isinstance(region, str) else None,
        "target": target if isinstance(target, str) else None,
        "data_loaded": snapshot.dataframe is not None,
        "pca_ready": snapshot.pca_result is not None,
        "impact_ready": snapshot.impact_result is not None,
        "simulation_ready": simulation_result is not None,
        "simulation_current": simulation_current,
        "simulation_region": simulation_result.get("region") if simulation_result else None,
        "simulation_target": simulation_result.get("target") if simulation_result else None,
    }
