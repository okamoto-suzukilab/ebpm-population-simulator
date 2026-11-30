"""Assemble bounded, read-only snapshots of the current analysis state."""

from __future__ import annotations

import copy
import hashlib
import json
from dataclasses import dataclass
from typing import Any

import pandas as pd

from app.services.analysis.twodmap import build_twodmap_dataset
from app.services.chatbot.adapters import (
    build_impact_evidence,
    build_overview_evidence,
    build_pca_evidence,
    build_simulation_evidence,
    build_twodmap_evidence,
)
from app.services.chatbot.evidence import AnalysisEvidencePack
from app.services.data_processor import (
    get_stored_dataframe,
    get_stored_impact_result,
    get_stored_pca_components_count,
    get_stored_pca_labels,
    get_stored_pca_result,
    get_stored_sheets,
)

SUPPORTED_SCREENS = frozenset({"overview", "pca", "impact", "twodmap", "simulation"})


@dataclass(slots=True)
class AnalysisSnapshot:
    dataframe: pd.DataFrame | None
    cause_dataframe: pd.DataFrame | None
    pca_result: dict[str, Any] | None
    pca_components_count: int | None
    pca_labels: dict[str, str]
    impact_result: dict[str, Any] | None


def snapshot_analysis_state() -> AnalysisSnapshot:
    """Copy shared state once so an assembly never observes partial mutation."""
    dataframe = get_stored_dataframe()
    cause_dataframe = get_stored_sheets("想定される原因")
    return AnalysisSnapshot(
        dataframe=None if dataframe is None else dataframe.copy(deep=True),
        cause_dataframe=None if cause_dataframe is None else cause_dataframe.copy(deep=True),
        pca_result=copy.deepcopy(get_stored_pca_result()),
        pca_components_count=get_stored_pca_components_count(),
        pca_labels=copy.deepcopy(get_stored_pca_labels() or {}),
        impact_result=copy.deepcopy(get_stored_impact_result()),
    )


def _context_version(snapshot: AnalysisSnapshot) -> str:
    digest = hashlib.sha256()
    for dataframe in (snapshot.dataframe, snapshot.cause_dataframe):
        if dataframe is None:
            digest.update(b"missing")
        else:
            digest.update(dataframe.to_json(orient="split", date_format="iso").encode("utf-8"))
    for value in (
        snapshot.pca_result,
        snapshot.pca_components_count,
        snapshot.pca_labels,
        snapshot.impact_result,
    ):
        digest.update(json.dumps(value, ensure_ascii=False, sort_keys=True, default=str).encode("utf-8"))
    return digest.hexdigest()[:16]


def current_context_version() -> str:
    """Return the version used to bind derived results to current analysis state."""
    return _context_version(snapshot_analysis_state())


def context_version_for_snapshot(snapshot: AnalysisSnapshot) -> str:
    """Return the deterministic version for an already-captured snapshot.

    Structured chat execution must derive capabilities and evidence from the
    same copy of analysis state.  Exposing this narrow helper avoids taking a
    second snapshot that could observe a later in-memory state.
    """
    if not isinstance(snapshot, AnalysisSnapshot):
        raise TypeError("snapshot must be an AnalysisSnapshot")
    return _context_version(snapshot)


def assemble_analysis_context(
    screen: str,
    region: str,
    *,
    target: str | None = None,
    simulation_result: dict[str, Any] | None = None,
    snapshot: AnalysisSnapshot | None = None,
    compare_region: str | None = None,
) -> AnalysisEvidencePack:
    """Build facts for one selected screen without changing stored analysis data."""
    if screen not in SUPPORTED_SCREENS:
        raise ValueError(f"unsupported screen: {screen}")
    if not isinstance(region, str) or not region.strip():
        raise ValueError("region must not be empty")

    current = snapshot or snapshot_analysis_state()
    simulation_copy = copy.deepcopy(simulation_result)
    version = _context_version(current)
    if simulation_copy is not None and str(simulation_copy.get("region")) != region:
        raise ValueError("simulation result region does not match selected region")
    simulation_is_current = (
        simulation_copy is not None
        and current.pca_result is not None
        and current.impact_result is not None
    )
    if simulation_is_current and simulation_copy.get("context_version") != version:
        raise ValueError("simulation result context_version does not match current analysis")
    state = {
        "data": "ready" if current.dataframe is not None else "missing",
        "cause_data": "ready" if current.cause_dataframe is not None else "missing",
        "pca": "ready" if current.pca_result is not None else "missing",
        "impact": "ready" if current.impact_result is not None else "missing",
        "simulation": "ready" if simulation_is_current else "missing",
    }
    facts = []

    if screen == "overview" and current.dataframe is not None:
        facts = build_overview_evidence(current.dataframe, region, version, compare_region)
    elif screen == "pca" and current.pca_result is not None:
        facts = build_pca_evidence(
            current.pca_result,
            region,
            version,
            n_components=current.pca_components_count,
            labels=current.pca_labels,
        )
    elif screen == "impact" and current.impact_result is not None:
        if not target:
            raise ValueError("target is required for impact context")
        facts = build_impact_evidence(current.impact_result, target, version, region)
    elif screen == "twodmap" and current.impact_result is not None and current.cause_dataframe is not None:
        if not target:
            raise ValueError("target is required for twodmap context")
        dataset = build_twodmap_dataset(
            current.impact_result,
            current.cause_dataframe,
            region,
            current.pca_result,
            target,
        )
        facts = build_twodmap_evidence(dataset, version)
    elif screen == "simulation" and simulation_is_current:
        facts = build_simulation_evidence(simulation_copy, version)

    relevant_state = {
        "overview": ("data",),
        "pca": ("pca",),
        "impact": ("pca", "impact"),
        "twodmap": ("cause_data", "pca", "impact"),
        "simulation": ("pca", "impact", "simulation"),
    }[screen]
    return AnalysisEvidencePack(
        context_version=version,
        region=region,
        screen=screen,
        analysis_state=tuple((name, state[name]) for name in relevant_state),
        facts=tuple(facts),
    )
