"""Decision table for Summary source availability."""

from __future__ import annotations

import copy
from dataclasses import FrozenInstanceError
from unittest.mock import patch

import pandas as pd
import pytest

from app.services.chatbot.context import AnalysisSnapshot, context_version_for_snapshot
from app.services.chatbot.summary_sources import (
    SCREENS,
    ScreenSourceStatus,
    build_summary_sources,
    resolve_summary_target,
)


def snapshot(**changes: object) -> AnalysisSnapshot:
    values = {
        "dataframe": pd.DataFrame({"市町村": ["水戸市"], "value": [1]}),
        "cause_dataframe": pd.DataFrame({"市町村": ["水戸市"]}),
        "pca_result": {"components": []},
        "pca_components_count": 1,
        "pca_labels": {},
        "impact_result": {"targets": {"人口増減率": {}}},
    }
    values.update(changes)
    return AnalysisSnapshot(**values)


def statuses(result: object) -> tuple[tuple[str, str, str | None], ...]:
    return tuple((item.screen, item.status, item.reason_code) for item in result.statuses)


def test_ready_order_lookup_and_frozen_records() -> None:
    state = snapshot()
    simulation = {"context_version": context_version_for_snapshot(state), "region": "水戸市", "target": "人口増減率"}
    result = build_summary_sources(state, simulation, region="水戸市", target="人口増減率")
    assert tuple(item.screen for item in result.statuses) == SCREENS
    assert all(item == ScreenSourceStatus(item.screen, "ready", None) for item in result.statuses)
    assert result.status_of("impact") == result.statuses[2]
    with pytest.raises(ValueError, match="unsupported screen"):
        result.status_of("unknown")
    with pytest.raises(FrozenInstanceError):
        result.region = "日立市"
    with pytest.raises(FrozenInstanceError):
        result.statuses[0].status = "missing"


@pytest.mark.parametrize(
    ("input_target", "impact", "expected"),
    [
        ("社会増減率", {"targets": {"社会増減率": {}, "人口増減率": {}}}, "社会増減率"),
        ("unknown", {"targets": {"社会増減率": {}, "人口増減率": {}}}, "人口増減率"),
        (None, {"targets": {"社会増減率": {}}}, None),
        ("unknown", {"targets": {"社会増減率": {}}}, None),
        ("社会増減率", {"targets": ["社会増減率"]}, None),
        ("社会増減率", None, None),
    ],
)
def test_target_resolution(input_target: str | None, impact: object, expected: str | None) -> None:
    assert resolve_summary_target(input_target, impact) == expected


@pytest.mark.parametrize(
    ("changes", "region", "target", "screen", "expected"),
    [
        ({"dataframe": None}, "水戸市", "人口増減率", "overview", ("missing", "missing_data")),
        ({}, "日立市", "人口増減率", "overview", ("missing", "missing_region")),
        ({}, None, "人口増減率", "overview", ("missing", "missing_region")),
        ({"dataframe": pd.DataFrame({"number": [1]})}, "水戸市", "人口増減率", "overview", ("missing", "missing_region")),
        ({"pca_result": None}, "水戸市", "人口増減率", "pca", ("missing", "missing_pca")),
        ({"impact_result": None}, "水戸市", "人口増減率", "impact", ("missing", "missing_impact")),
        ({"impact_result": {"targets": {"社会増減率": {}}}}, "水戸市", None, "impact", ("missing", "missing_target")),
        ({"impact_result": None}, "水戸市", "人口増減率", "twodmap", ("missing", "missing_impact")),
        ({"impact_result": {"targets": {}}}, "水戸市", None, "twodmap", ("missing", "missing_target")),
        ({"cause_dataframe": None}, "水戸市", "人口増減率", "twodmap", ("missing", "missing_cause_data")),
        ({"cause_dataframe": pd.DataFrame(), "impact_result": {"targets": {"other": {}}}}, "水戸市", "other", "twodmap", ("missing", "unsupported_twodmap_target")),
    ],
)
def test_screen_reasons(changes: dict, region: str | None, target: str | None, screen: str, expected: tuple) -> None:
    result = build_summary_sources(snapshot(**changes), None, region=region, target=target)
    source = result.status_of(screen)
    assert (source.status, source.reason_code) == expected


def test_nonstandard_region_header_is_detected() -> None:
    state = snapshot(dataframe=pd.DataFrame({"自治体名": ["水戸市"]}))
    assert build_summary_sources(state, None, region="水戸市", target=None).status_of("overview").status == "ready"


@pytest.mark.parametrize(
    ("overrides", "expected"),
    [
        ({"context_version": "old", "region": "日立市", "target": "other"}, ("stale", "simulation_stale")),
        ({"region": "日立市", "target": "other"}, ("mismatch", "simulation_region_mismatch")),
        ({"target": "other"}, ("mismatch", "simulation_target_mismatch")),
        ({}, ("ready", None)),
    ],
)
def test_simulation_scope_and_precedence(overrides: dict, expected: tuple) -> None:
    state = snapshot()
    base = build_summary_sources(state, None, region="水戸市", target="人口増減率")
    simulation = {"context_version": base.context_version, "region": "水戸市", "target": "人口増減率"}
    simulation.update(overrides)
    result = build_summary_sources(state, simulation, region="水戸市", target="人口増減率")
    assert (result.status_of("simulation").status, result.status_of("simulation").reason_code) == expected
    assert statuses(result)[:4] == statuses(base)[:4]
    assert (base.status_of("simulation").status, base.status_of("simulation").reason_code) == (
        "missing", "missing_simulation"
    )


def test_snapshot_is_read_once_and_inputs_are_unchanged() -> None:
    state = snapshot()
    simulation = {"context_version": context_version_for_snapshot(state), "region": "水戸市", "target": "人口増減率"}
    original = copy.deepcopy(simulation)
    original_dataframe = state.dataframe.copy(deep=True)
    original_impact = copy.deepcopy(state.impact_result)
    with patch("app.services.chatbot.summary_sources.context_version_for_snapshot", wraps=context_version_for_snapshot) as version:
        result = build_summary_sources(state, simulation, region="水戸市", target="人口増減率")
    version.assert_called_once_with(state)
    assert result.context_version == original["context_version"]
    assert simulation == original
    pd.testing.assert_frame_equal(state.dataframe, original_dataframe)
    assert state.impact_result == original_impact
