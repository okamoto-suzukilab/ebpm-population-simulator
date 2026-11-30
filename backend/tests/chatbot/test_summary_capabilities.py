"""Contract tests for the Summary analysis-status capability."""

from __future__ import annotations

import pandas as pd
import pytest
from unittest.mock import patch

from app.services.chatbot.context import AnalysisSnapshot
from app.services.chatbot.labels import SCREEN_LABELS
from app.services.chatbot.planner.capabilities import (
    DEFAULT_CAPABILITY_REGISTRY,
    SUMMARY_POLICY_LIMITATION,
)
from app.services.chatbot.planner.execution import execute_operation_plan
from app.services.chatbot.planner.facts import build_capability_fact_pack
from app.services.chatbot.planner.models import Operation, OperationAction, OperationPlan, PlannerScreen
from app.services.chatbot.planner.summary_capabilities import _OPEN_QUESTION_ITEMS, build_summary_capability_handlers
from app.services.chatbot.planner.impact_capabilities import build_impact_capability_handlers
from app.services.chatbot.planner.overview_capabilities import build_overview_capability_handlers
from app.services.chatbot.planner.simulation_capabilities import build_simulation_capability_handlers
from app.services.chatbot.summary_sources import (
    SCREENS,
    ScreenSourceStatus,
    SummarySources,
    build_summary_sources,
)
from evals.chatbot.run_overview_evaluation import fixed_overview_dataframe


_FEATURES = ("雇用", "住宅", "医療", "所得")
_QUADRANTS = ("強み×機会", "弱み×機会", "弱み×脅威", "強み×脅威")
_POSITIONS = (
    "標準化値が平均以上・寄与度が正",
    "標準化値が平均未満・寄与度が正",
    "標準化値が平均未満・寄与度が負",
    "標準化値が平均以上・寄与度が負",
)


def _crosscheck_sources(*, twodmap: str = "ready", simulation: str = "ready") -> SummarySources:
    return SummarySources("水戸市", "人口増減率", "analysis-v1", (
        ScreenSourceStatus("overview", "ready", None),
        ScreenSourceStatus("pca", "ready", None),
        ScreenSourceStatus("impact", "ready", None),
        ScreenSourceStatus("twodmap", twodmap, None if twodmap == "ready" else "unsupported_twodmap_target"),
        ScreenSourceStatus("simulation", simulation, None if simulation == "ready" else "simulation_stale"),
    ))


def _crosscheck_snapshot() -> AnalysisSnapshot:
    return AnalysisSnapshot(
        dataframe=pd.DataFrame({"市町村": ["水戸市"]}),
        cause_dataframe=pd.DataFrame({"市町村": ["水戸市"], **{name: [1] for name in _FEATURES}}),
        pca_result={"components": []},
        pca_components_count=1,
        pca_labels={},
        impact_result={
            "n_components": 1,
            "targets": {"人口増減率": {
                "contributions": {"labels": list(_FEATURES), "values": [0.4, -0.3, 0.2, -0.1]},
            }},
            "derived_contributions": {"人口増減率": {
                "labels": list(_FEATURES), "values": [0.4, -0.3, 0.2, -0.1],
            }},
        },
    )


def _simulation_result() -> dict:
    return {
        "region": "水戸市", "target": "人口増減率", "context_version": "analysis-v1",
        "baseline": {"predicted": -0.5, "actual": -0.6},
        "after": -0.3, "delta": 0.2, "unit": "%ポイント",
        "variable_effects": [{
            "name": "住宅", "mode": "percent", "change_rate": 10.0,
            "value_before": 1.0, "value_after": 1.1, "target_delta": 0.2,
        }],
        "pc_effects": [],
    }


def _twodmap_dataset() -> dict:
    return {
        "region": "水戸市", "target": "人口増減率",
        "points": [
            {"name": name, "x": x, "y": y, "quadrant": quadrant, "dominant_pc": 1}
            for name, x, y, quadrant in zip(
                _FEATURES, (1.0, -1.0, -1.0, 1.0), (0.4, 0.3, -0.2, -0.1), _QUADRANTS,
            )
        ],
    }


def _crosscheck_plan(limit: int = 4) -> OperationPlan:
    return OperationPlan(
        screen=PlannerScreen.SUMMARY,
        region="水戸市",
        operations=(
            Operation(action=OperationAction.SELECT, object="target", values=("人口増減率",)),
            Operation(action=OperationAction.RANK, metric="coefficient", limit=limit),
        ),
    )


def _snapshot() -> AnalysisSnapshot:
    return AnalysisSnapshot(
        dataframe=pd.DataFrame({"市町村": ["水戸市"]}),
        cause_dataframe=pd.DataFrame({"市町村": ["水戸市"]}),
        pca_result={"components": []},
        pca_components_count=1,
        pca_labels={},
        impact_result={"targets": {"人口増減率": {}}},
    )


def _plan() -> OperationPlan:
    return OperationPlan(
        screen=PlannerScreen.SUMMARY,
        region="水戸市",
        operations=(Operation(action=OperationAction.SUMMARIZE, object="summary_analysis_status"),),
    )


def test_registry_has_summary_status_capability_with_exact_contract() -> None:
    spec = DEFAULT_CAPABILITY_REGISTRY.get("get_summary_analysis_status")
    assert spec is not None
    assert spec.name == "get_summary_analysis_status"
    assert spec.actions == frozenset({OperationAction.SUMMARIZE})
    assert spec.required_arguments == ("region",)
    assert spec.output_fields == (
        "screen", "screen_label", "status", "reason_code", "region", "target",
    )
    assert SUMMARY_POLICY_LIMITATION in spec.limitations


def test_ready_sources_execute_and_generate_summary_fact_ids() -> None:
    state = _snapshot()
    sources = build_summary_sources(state, None, region="水戸市", target="人口増減率")
    simulation = {
        "context_version": sources.context_version,
        "region": "水戸市",
        "target": "人口増減率",
    }
    sources = build_summary_sources(state, simulation, region="水戸市", target="人口増減率")

    execution = execute_operation_plan(_plan(), build_summary_capability_handlers(sources))
    records = execution.capabilities[0].records
    facts = build_capability_fact_pack(execution, context_version=sources.context_version)

    assert len(records) == len(facts.facts) == 5
    assert tuple(record["screen"] for record in records) == SCREENS
    assert all(record["status"] == "ready" for record in records)
    assert all(record["reason_code"] is None for record in records)
    assert all(record["screen_label"] == SCREEN_LABELS[record["screen"]] for record in records)
    output_fields = DEFAULT_CAPABILITY_REGISTRY.get("get_summary_analysis_status").output_fields
    assert all(set(record) == set(output_fields) for record in records)
    assert all(fact.fact_id.startswith("summary:") for fact in facts.facts)


def test_unavailable_sources_keep_all_five_status_records() -> None:
    statuses = (
        ScreenSourceStatus("overview", "ready", None),
        ScreenSourceStatus("pca", "missing", "missing_pca"),
        ScreenSourceStatus("impact", "missing", "missing_target"),
        ScreenSourceStatus("twodmap", "missing", "missing_target"),
        ScreenSourceStatus("simulation", "stale", "simulation_stale"),
    )
    sources = SummarySources("水戸市", None, "ctx-1", statuses)

    execution = execute_operation_plan(_plan(), build_summary_capability_handlers(sources))
    records = execution.capabilities[0].records

    assert tuple((record["status"], record["reason_code"]) for record in records) == tuple(
        (item.status, item.reason_code) for item in statuses
    )
    assert all(record["target"] is None and record["region"] == "水戸市" for record in records)


def test_handler_rejects_another_region_without_changing_sources() -> None:
    sources = build_summary_sources(_snapshot(), None, region="水戸市", target="人口増減率")
    handler = build_summary_capability_handlers(sources)["get_summary_analysis_status"]

    with pytest.raises(ValueError, match="region does not match"):
        handler({"region": "日立市"})
    assert sources.region == "水戸市"
    assert len(sources.statuses) == 5


def test_existing_screen_registry_counts_remain_unchanged() -> None:
    expected = {
        PlannerScreen.PCA: 8,
        PlannerScreen.IMPACT: 6,
        PlannerScreen.TWODMAP: 4,
        PlannerScreen.SIMULATION: 5,
        PlannerScreen.OVERVIEW: 9,
    }
    for screen, count in expected.items():
        assert len(DEFAULT_CAPABILITY_REGISTRY.for_screen(screen)) == count


_CROSSCHECK_FIELDS = (
    "region", "target", "overview_status", "overview_value_ratio",
    "overview_deviation_score", "overview_rank", "overview_region_count",
    "impact_status", "impact_adjusted_r_squared", "simulation_status",
    "simulation_before_predicted", "simulation_after", "simulation_delta",
    "simulation_unit",
)


def _crosscheck_state() -> tuple[AnalysisSnapshot, dict[str, object], SummarySources]:
    snapshot = AnalysisSnapshot(
        dataframe=fixed_overview_dataframe(),
        cause_dataframe=None,
        pca_result=None,
        pca_components_count=None,
        pca_labels={},
        impact_result={"n_components": 1, "targets": {
            "人口増減率": {"adj_r_squared": 0.64, "contributions": {
                "labels": ["住宅"], "values": [0.3],
            }},
        }, "derived_contributions": {}},
    )
    sources = build_summary_sources(snapshot, None, region="水戸市", target="人口増減率")
    simulation: dict[str, object] = {
        "context_version": sources.context_version,
        "region": "水戸市", "target": "人口増減率",
        "baseline": {"predicted": -0.5, "actual": -0.6},
        "after": -0.2, "delta": 0.3, "unit": "%ポイント",
        "variable_effects": [{"target_delta": 0.3}],
    }
    sources = build_summary_sources(snapshot, simulation, region="水戸市", target="人口増減率")
    return snapshot, simulation, sources


def _crosscheck(
    sources: SummarySources,
    snapshot: AnalysisSnapshot,
    simulation: dict[str, object] | None,
) -> dict[str, object]:
    handler = build_summary_capability_handlers(sources, snapshot, simulation)[
        "get_summary_target_crosscheck"
    ]
    return handler({"region": "水戸市", "target": "人口増減率"})


def test_crosscheck_registry_and_ready_values_match_existing_handlers() -> None:
    spec = DEFAULT_CAPABILITY_REGISTRY.get("get_summary_target_crosscheck")
    assert spec is not None
    assert spec.screen is PlannerScreen.SUMMARY
    assert spec.actions == frozenset({
        OperationAction.SELECT, OperationAction.SUMMARIZE, OperationAction.COMPARE,
    })
    assert spec.required_arguments == ("region", "target")
    assert spec.output_fields == _CROSSCHECK_FIELDS
    assert spec.accepted_objects == frozenset({"target"})

    snapshot, simulation, sources = _crosscheck_state()
    record = _crosscheck(sources, snapshot, simulation)
    overview = build_overview_capability_handlers(
        snapshot.dataframe, sheet_names=(), is_pca_ready=False, is_impact_ready=True,
    )["get_overview_region_metric"]({"region": "水戸市", "metric": "人口増減率"})[0]
    impact = build_impact_capability_handlers(snapshot.impact_result)[
        "get_impact_target_summary"
    ]({"target": "人口増減率"})
    before_after = build_simulation_capability_handlers(simulation)[
        "get_simulation_before_after"
    ]({"region": "水戸市", "target": "人口増減率"})

    assert tuple(record) == spec.output_fields
    assert set(record) == set(spec.output_fields)
    assert record["overview_value_ratio"] == overview["selected_value_ratio"]
    assert record["overview_deviation_score"] == overview["deviation_score"]
    assert record["overview_rank"] == overview["rank"]
    assert record["overview_region_count"] == overview["region_count"]
    assert record["impact_adjusted_r_squared"] == impact["adjusted_r_squared"]
    assert record["simulation_before_predicted"] == before_after["before_predicted"]
    assert record["simulation_after"] == before_after["after"]
    assert record["simulation_delta"] == before_after["delta"]
    assert record["simulation_unit"] == before_after["unit"]
    assert (record["overview_status"], record["impact_status"], record["simulation_status"]) == (
        "ready", "ready", "ready",
    )


def test_crosscheck_executes_select_target_with_bound_region_and_target() -> None:
    snapshot, simulation, sources = _crosscheck_state()
    plan = OperationPlan(
        screen=PlannerScreen.SUMMARY,
        region="水戸市",
        operations=(Operation(
            action=OperationAction.SELECT,
            object="target",
            values=("人口増減率",),
        ),),
    )

    execution = execute_operation_plan(
        plan, build_summary_capability_handlers(sources, snapshot, simulation),
    )

    assert len(execution.capabilities) == 1
    crosscheck = execution.capabilities[0]
    assert crosscheck.capability_name == "get_summary_target_crosscheck"
    assert dict(crosscheck.arguments) == {"region": "水戸市", "target": "人口増減率"}
    assert dict(crosscheck.records[0]) == _crosscheck(sources, snapshot, simulation)


@pytest.mark.parametrize("change,expected", [
    ({"context_version": "old"}, "stale"),
    ({"region": "日立市"}, "mismatch"),
    ({"target": "転入率"}, "mismatch"),
    (None, "missing"),
])
def test_crosscheck_omits_unavailable_simulation_but_keeps_other_values(change, expected) -> None:
    snapshot, simulation, _ = _crosscheck_state()
    changed = None if change is None else {**simulation, **change}
    sources = build_summary_sources(snapshot, changed, region="水戸市", target="人口増減率")
    with patch(
        "app.services.chatbot.planner.summary_capabilities.build_simulation_capability_handlers"
    ) as simulation_builder:
        record = _crosscheck(sources, snapshot, changed)
    simulation_builder.assert_not_called()
    assert record["simulation_status"] == expected
    assert all(record[field] is None for field in (
        "simulation_before_predicted", "simulation_after", "simulation_delta", "simulation_unit",
    ))
    assert record["overview_value_ratio"] is not None
    assert record["impact_adjusted_r_squared"] == 0.64


def test_crosscheck_does_not_call_handlers_for_missing_screens() -> None:
    snapshot = AnalysisSnapshot(None, None, None, None, {}, None)
    sources = SummarySources("水戸市", "人口増減率", "v1", (
        ScreenSourceStatus("overview", "missing", "missing_data"),
        ScreenSourceStatus("impact", "missing", "missing_impact"),
        ScreenSourceStatus("simulation", "missing", "missing_simulation"),
    ))
    with (
        patch("app.services.chatbot.planner.summary_capabilities.build_overview_capability_handlers") as overview,
        patch("app.services.chatbot.planner.summary_capabilities.build_impact_capability_handlers") as impact,
        patch("app.services.chatbot.planner.summary_capabilities.build_simulation_capability_handlers") as simulation,
    ):
        record = _crosscheck(sources, snapshot, None)
    overview.assert_not_called()
    impact.assert_not_called()
    simulation.assert_not_called()
    assert all(record[field] is None for field in _CROSSCHECK_FIELDS if field.endswith((
        "_ratio", "_score", "_rank", "_count", "_squared", "_predicted", "_after", "_delta", "_unit",
    )))
    assert (record["overview_status"], record["impact_status"], record["simulation_status"]) == (
        "missing", "missing", "missing",
    )


def test_crosscheck_rejects_different_target() -> None:
    snapshot, simulation, sources = _crosscheck_state()
    handler = build_summary_capability_handlers(sources, snapshot, simulation)[
        "get_summary_target_crosscheck"
    ]
    with pytest.raises(ValueError, match="region or target"):
        handler({"region": "水戸市", "target": "転入率"})

def test_crosscheck_registry_contract() -> None:
    spec = DEFAULT_CAPABILITY_REGISTRY.get("get_summary_feature_crosscheck")
    assert spec is not None
    assert spec.actions == frozenset({
        OperationAction.SELECT, OperationAction.RANK, OperationAction.INTERSECT,
    })
    assert spec.required_arguments == ("region", "target", "limit")
    assert spec.optional_arguments == ("features",)
    assert spec.output_fields == (
        "region", "target", "feature", "impact_status", "impact_coefficient",
        "impact_rank", "impact_direction", "impact_unit", "twodmap_status",
        "twodmap_position", "twodmap_x", "twodmap_y", "simulation_status",
        "simulation_changed", "simulation_prediction_delta", "simulation_prediction_unit",
    )


def test_crosscheck_executes_public_plan_with_rank_and_exact_fields(monkeypatch) -> None:
    dataset_calls = []
    def dataset_builder(*args):
        dataset_calls.append(args)
        return _twodmap_dataset()
    monkeypatch.setattr(
        "app.services.chatbot.planner.summary_capabilities.build_twodmap_dataset",
        dataset_builder,
    )
    sources = _crosscheck_sources()
    snapshot = _crosscheck_snapshot()
    handlers = build_summary_capability_handlers(sources, snapshot, _simulation_result())
    execution = execute_operation_plan(_crosscheck_plan(3), handlers)
    records = execution.capabilities[0].records
    fields = DEFAULT_CAPABILITY_REGISTRY.get("get_summary_feature_crosscheck").output_fields

    assert len(dataset_calls) == 1
    assert dataset_calls[0][0] is snapshot.impact_result
    assert dataset_calls[0][1] is snapshot.cause_dataframe
    assert dataset_calls[0][2:] == ("水戸市", snapshot.pca_result, "人口増減率")
    assert tuple(record["feature"] for record in records) == _FEATURES[:3]
    assert tuple(record["impact_rank"] for record in records) == (1, 2, 3)
    assert all(set(record) == set(fields) for record in records)
    assert records[0]["impact_coefficient"] == 0.4
    assert records[1]["impact_direction"] == "negative"
    assert records[1]["simulation_changed"] is True
    assert records[1]["simulation_prediction_delta"] == 0.2
    assert records[1]["simulation_prediction_unit"] == "%ポイント"
    assert records[0]["simulation_changed"] is False
    assert records[0]["simulation_prediction_delta"] is None


def test_crosscheck_all_four_positions_avoid_swot_terms(monkeypatch) -> None:
    monkeypatch.setattr(
        "app.services.chatbot.planner.summary_capabilities.build_twodmap_dataset",
        lambda *args: _twodmap_dataset(),
    )
    handlers = build_summary_capability_handlers(
        _crosscheck_sources(), _crosscheck_snapshot(), _simulation_result(),
    )
    records = execute_operation_plan(_crosscheck_plan(), handlers).capabilities[0].records

    assert tuple(record["twodmap_position"] for record in records) == _POSITIONS
    assert tuple(record["twodmap_x"] for record in records) == (1.0, -1.0, -1.0, 1.0)
    assert tuple(record["twodmap_y"] for record in records) == (0.4, 0.3, -0.2, -0.1)
    assert not any(term in str(record) for record in records for term in ("強み", "弱み", "機会", "脅威", "SWOT"))


def test_crosscheck_requested_features_use_exact_names_and_skip_unknown() -> None:
    handlers = build_summary_capability_handlers(
        _crosscheck_sources(twodmap="missing", simulation="stale"), _crosscheck_snapshot(),
    )
    plan = OperationPlan(
        screen=PlannerScreen.SUMMARY, region="水戸市",
        operations=(
            Operation(action=OperationAction.SELECT, object="target", values=("人口増減率",)),
            Operation(action=OperationAction.SELECT, object="features", values=("住宅", "住宅 ", "未知", "雇用")),
            Operation(action=OperationAction.RANK, metric="coefficient", limit=1),
        ),
    )
    records = execute_operation_plan(plan, handlers).capabilities[0].records

    assert tuple(record["feature"] for record in records) == ("住宅", "雇用")
    assert tuple(record["impact_rank"] for record in records) == (2, 1)
    assert all(record["twodmap_position"] is None for record in records)
    assert all(record["simulation_changed"] is None for record in records)


def test_crosscheck_single_requested_feature_passes_public_plan() -> None:
    handlers = build_summary_capability_handlers(
        _crosscheck_sources(twodmap="missing", simulation="stale"), _crosscheck_snapshot(),
    )
    plan = OperationPlan(
        screen=PlannerScreen.SUMMARY, region="水戸市",
        operations=(
            Operation(action=OperationAction.SELECT, object="target", values=("人口増減率",)),
            Operation(action=OperationAction.SELECT, object="features", values=("住宅",)),
            Operation(action=OperationAction.RANK, metric="coefficient", limit=1),
        ),
    )
    records = execute_operation_plan(plan, handlers).capabilities[0].records
    assert tuple(record["feature"] for record in records) == ("住宅",)


def test_crosscheck_unavailable_impact_returns_no_records() -> None:
    sources = SummarySources("水戸市", None, "analysis-v1", (
        ScreenSourceStatus("overview", "ready", None),
        ScreenSourceStatus("pca", "missing", "missing_pca"),
        ScreenSourceStatus("impact", "missing", "missing_impact"),
        ScreenSourceStatus("twodmap", "missing", "missing_impact"),
        ScreenSourceStatus("simulation", "missing", "missing_simulation"),
    ))
    handler = build_summary_capability_handlers(sources)["get_summary_feature_crosscheck"]
    assert handler({"region": "水戸市", "target": None, "limit": 3}) == ()


def test_crosscheck_missing_position_preserves_impact(monkeypatch) -> None:
    dataset = _twodmap_dataset()
    dataset["points"][0].update(x=None, quadrant=None)
    monkeypatch.setattr(
        "app.services.chatbot.planner.summary_capabilities.build_twodmap_dataset",
        lambda *args: dataset,
    )
    handlers = build_summary_capability_handlers(
        _crosscheck_sources(), _crosscheck_snapshot(), _simulation_result(),
    )
    record = execute_operation_plan(_crosscheck_plan(1), handlers).capabilities[0].records[0]
    assert record["impact_coefficient"] == 0.4
    assert record["twodmap_position"] is None
    assert record["twodmap_x"] is None
    assert record["twodmap_y"] is None


def _open_question_snapshot(*, no_position: bool = False) -> AnalysisSnapshot:
    features = ["住宅", "所得", "医療"]
    impact = {
        "n_components": 1,
        "targets": {"人口増減率": {
            "contributions": {"labels": features, "values": [0.8, -0.6, 0.3]},
        }},
        "derived_contributions": {"人口増減率": {
            "labels": features, "values": [0.8, -0.6, 0.3],
        }},
    }
    return AnalysisSnapshot(
        dataframe=pd.DataFrame({"市町村": ["水戸市", "日立市", "土浦市"]}),
        cause_dataframe=pd.DataFrame({
            "市町村": ["水戸市", "日立市", "土浦市"],
            "住宅": [2, 1, 3],
            "所得": [5, 3, 4],
            "医療": [1, 1, 1] if no_position else [1, 3, 2],
        }),
        pca_result={"components": []},
        pca_components_count=1,
        pca_labels={},
        impact_result=impact,
    )


def _open_question_sources(
    *, no_position: bool = False, changed: tuple[str, ...] = ("住宅", "所得", "医療"),
) -> tuple[AnalysisSnapshot, SummarySources, dict[str, object]]:
    snapshot = _open_question_snapshot(no_position=no_position)
    preliminary = build_summary_sources(snapshot, None, region="水戸市", target="人口増減率")
    simulation = {
        "context_version": preliminary.context_version,
        "region": "水戸市",
        "target": "人口増減率",
        "variable_effects": [{"name": name} for name in changed],
    }
    sources = build_summary_sources(snapshot, simulation, region="水戸市", target="人口増減率")
    return snapshot, sources, simulation


def _questions(
    sources: SummarySources, snapshot: AnalysisSnapshot | None = None,
    simulation: dict[str, object] | None = None,
) -> tuple[dict[str, object], ...]:
    handler = build_summary_capability_handlers(
        sources, snapshot=snapshot, simulation_result=simulation
    )["get_summary_open_questions"]
    return handler({"region": sources.region})


def test_open_question_registry_and_output_contract() -> None:
    spec = DEFAULT_CAPABILITY_REGISTRY.get("get_summary_open_questions")
    assert spec is not None
    assert spec.screen == PlannerScreen.SUMMARY
    assert spec.actions == frozenset({OperationAction.RECOMMEND_NEXT, OperationAction.SUMMARIZE})
    assert spec.required_arguments == ("region",)
    assert spec.output_fields == (
        "item", "reason_code", "next_screen", "next_screen_label", "feature",
    )
    assert "次に確認する画面の候補であり、優先して実施すべき施策を示すものではない。" in spec.limitations
    for record in _questions(SummarySources("水戸市", None, "v1", (
        ScreenSourceStatus("overview", "missing", "missing_data"),
        ScreenSourceStatus("pca", "missing", "missing_pca"),
        ScreenSourceStatus("impact", "missing", "missing_impact"),
        ScreenSourceStatus("twodmap", "missing", "missing_impact"),
        ScreenSourceStatus("simulation", "missing", "missing_simulation"),
    ))):
        assert set(record) == set(spec.output_fields)
        assert record["next_screen_label"] == SCREEN_LABELS[record["next_screen"]]


def test_open_questions_execute_through_summary_plan() -> None:
    snapshot, sources, simulation = _open_question_sources()
    plan = OperationPlan(
        screen=PlannerScreen.SUMMARY,
        region="水戸市",
        operations=(Operation(action=OperationAction.RECOMMEND_NEXT, object="summary_open_questions"),),
    )
    execution = execute_operation_plan(
        plan, build_summary_capability_handlers(
            sources, snapshot=snapshot, simulation_result=simulation
        )
    )
    assert tuple(item.capability_name for item in execution.capabilities) == (
        "get_summary_open_questions",
    )
    assert execution.capabilities[0].records[0]["reason_code"] == "none"


def test_open_questions_return_unready_screens_in_source_order_and_home_for_data() -> None:
    statuses = (
        ScreenSourceStatus("overview", "missing", "missing_data"),
        ScreenSourceStatus("pca", "missing", "missing_pca"),
        ScreenSourceStatus("impact", "missing", "missing_target"),
        ScreenSourceStatus("twodmap", "missing", "missing_cause_data"),
        ScreenSourceStatus("simulation", "stale", "simulation_stale"),
    )
    records = _questions(SummarySources("水戸市", None, "v1", statuses))
    assert tuple(record["reason_code"] for record in records) == tuple(item.reason_code for item in statuses)
    assert tuple(record["next_screen"] for record in records) == (
        "home", "pca", "impact", "home", "simulation",
    )
    assert all(record["feature"] is None for record in records)
    assert all(record["item"] == _OPEN_QUESTION_ITEMS[record["reason_code"]] for record in records)


def test_open_questions_report_unchanged_top_coefficients_in_rank_order() -> None:
    snapshot, sources, simulation = _open_question_sources(changed=("住宅",))
    records = _questions(sources, snapshot, simulation)
    assert [(record["reason_code"], record["feature"], record["next_screen"]) for record in records] == [
        ("feature_not_simulated", "所得", "simulation"),
        ("feature_not_simulated", "医療", "simulation"),
    ]


def test_open_questions_report_top_feature_without_twodmap_position() -> None:
    snapshot, sources, simulation = _open_question_sources(no_position=True)
    records = _questions(sources, snapshot, simulation)
    assert [(record["reason_code"], record["feature"]) for record in records] == [
        ("feature_missing_in_twodmap", "医療"),
    ]


def test_open_questions_return_only_none_when_everything_is_checked() -> None:
    snapshot, sources, simulation = _open_question_sources()
    assert _questions(sources, snapshot, simulation) == ({
        "item": "未確認事項はありません",
        "reason_code": "none",
        "next_screen": "summary",
        "next_screen_label": SCREEN_LABELS["summary"],
        "feature": None,
    },)


def test_open_question_items_cover_every_source_reason_code() -> None:
    assert set(_OPEN_QUESTION_ITEMS) == {
        "missing_data", "missing_region", "missing_pca", "missing_impact", "missing_target",
        "missing_cause_data", "unsupported_twodmap_target", "missing_simulation",
        "simulation_stale", "simulation_region_mismatch", "simulation_target_mismatch",
        "feature_not_simulated", "feature_missing_in_twodmap", "none",
    }


def test_open_questions_never_use_stale_simulation_for_feature_candidates() -> None:
    snapshot, sources, simulation = _open_question_sources(changed=())
    stale = dict(simulation, context_version="old")
    sources = build_summary_sources(snapshot, stale, region="水戸市", target="人口増減率")
    records = _questions(sources, snapshot, stale)
    assert "simulation_stale" in [record["reason_code"] for record in records]
    assert "feature_not_simulated" not in [record["reason_code"] for record in records]


def test_open_questions_reject_mismatched_snapshot_and_ready_simulation() -> None:
    snapshot, sources, simulation = _open_question_sources()
    handler = build_summary_capability_handlers(
        sources, snapshot=snapshot, simulation_result=simulation
    )["get_summary_open_questions"]
    with pytest.raises(ValueError, match="region does not match"):
        handler({"region": "日立市"})
    with pytest.raises(ValueError, match="simulation result does not match"):
        _questions(sources, snapshot, dict(simulation, target="社会増減率"))
    with pytest.raises(ValueError, match="analysis snapshot does not match"):
        _questions(sources, _open_question_snapshot(no_position=True), simulation)
