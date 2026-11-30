"""Public schemas and safe dispatch behavior for the opt-in agent."""

from __future__ import annotations

import pandas as pd

from app.services.chatbot.agent.analysis_state_tool import describe_analysis_state
from app.services.chatbot.agent.manual_tool import search_manual
from app.services.chatbot.agent.tools import ToolDispatcher, build_tool_definitions
from app.services.chatbot.context import AnalysisSnapshot
from evals.chatbot.run_overview_evaluation import FIXED_OVERVIEW_SHEET_NAMES, fixed_overview_dataframe


def _empty_snapshot() -> AnalysisSnapshot:
    return AnalysisSnapshot(None, None, None, None, {}, None)


def test_tool_schemas_follow_registry_without_knowledge_or_clarification() -> None:
    definitions = build_tool_definitions()
    names = [item["function"]["name"] for item in definitions]
    assert len(names) == len(set(names)) == 33
    assert "get_pca_interpretation_guidance" not in names
    assert not any(name.startswith("request_") for name in names)
    assert {"describe_analysis_state", "search_manual"} <= set(names)
    for item in definitions:
        parameters = item["function"]["parameters"]
        assert parameters["type"] == "object"
        assert set(parameters["required"]) <= set(parameters["properties"])
        assert parameters["additionalProperties"] is False


def test_missing_analysis_returns_structured_error() -> None:
    dispatcher = ToolDispatcher(_empty_snapshot(), {"screen": "pca", "region": "水戸市"}, simulation_result=None)
    result = dispatcher.dispatch("get_pca_screen_summary", {})
    assert result["error"]["code"] == "tool_unavailable"
    assert "未実行" in result["error"]["message"]


def test_state_is_derived_from_captured_snapshot() -> None:
    result = describe_analysis_state(_empty_snapshot(), {"screen": "overview", "region": "水戸市"}, None)
    assert result["screen_label"] == "現状把握"
    assert result["region"] == "水戸市"
    assert result["data_loaded"] is False
    assert result["simulation_ready"] is False


def test_manual_search_is_bounded_and_preserves_source() -> None:
    result = search_manual(
        "操作方法", embed_query=lambda query: query,
        search_index=lambda query, top_k: [
            {"section": "見出し", "text": "本文" * 1000, "source": "manual.md", "embedding": [1.0]},
        ],
    )
    assert result == [{"section": "見出し", "text": "本文" * 900, "source": "manual.md"}]
    assert "embedding" not in result[0]


def test_bad_arguments_and_unknown_tools_are_tool_results() -> None:
    dispatcher = ToolDispatcher(_empty_snapshot(), {}, simulation_result=None)
    assert dispatcher.dispatch("get_pca_component_details", "{")["error"]["code"] == "invalid_arguments"
    assert dispatcher.dispatch("get_pca_component_details", {})["error"]["code"] == "tool_unavailable"
    assert dispatcher.dispatch("request_pca_clarification", {})["error"]["code"] == "unknown_tool"


def test_stale_simulation_is_not_used() -> None:
    dispatcher = ToolDispatcher(
        _empty_snapshot(), {"screen": "simulation", "region": "水戸市", "target": "人口増減率"},
        simulation_result={"context_version": "old", "region": "水戸市", "target": "人口増減率"},
    )
    result = dispatcher.dispatch("get_simulation_before_after", {"region": "水戸市", "target": "人口増減率"})
    assert result["error"]["code"] == "tool_unavailable"
    assert "一致しません" in result["error"]["message"]


def test_impact_component_coefficients_and_gap_are_dispatched_with_kind_warning() -> None:
    from app.services.chatbot.agent.candidate_blocks import BLOCK_TOOL_HINTS

    impact = {
        "n_components": 1, "pc_labels": {},
        "targets": {"転入率": {"adj_r_squared": 0.5, "coefficients": {"PC1": 0.16}, "std_err": {"PC1": 0.04},
                               "p_values": {"PC1": 0.001},
                               "contributions": {"labels": ["雇用"], "values": [0.3]}}},
        "derived_contributions": {},
        "fit_data": {"転入率": [{"region": "水戸市", "actual": 4.2, "predicted": 3.8}]},
    }
    snapshot = AnalysisSnapshot(None, None, None, None, {}, impact)
    dispatcher = ToolDispatcher(snapshot, {"screen": "impact", "target": "転入率"}, simulation_result=None)

    coefficients = dispatcher.dispatch("get_impact_component_coefficients", {"target": "転入率"})
    gap = dispatcher.dispatch("get_impact_fit_gap", {"target": "転入率", "region": "水戸市"})

    assert coefficients["data"][0]["coefficient"] == 0.16
    assert any("取り違えない" in item for item in coefficients["limitations"])
    assert gap["data"]["actual_percent"] == 4.2
    assert any("実測値 − 推定値" in item for item in gap["limitations"])
    definitions = {item["function"]["name"]: item["function"] for item in build_tool_definitions()}
    assert "get_impact_component_coefficients" in definitions["get_impact_top_coefficients"]["description"]
    assert definitions["get_impact_fit_gap"]["parameters"]["required"] == ["target"]
    assert BLOCK_TOOL_HINTS["impact.pc_coefficients"] == ("get_impact_component_coefficients",)
    assert BLOCK_TOOL_HINTS["impact.gap"] == ("get_impact_fit_gap",)


def test_overview_migration_reads_the_sheet_given_to_the_dispatcher() -> None:
    snapshot = AnalysisSnapshot(fixed_overview_dataframe(), None, None, None, {}, None)
    context = {"screen": "overview", "region": "水戸市"}

    migration_sheet = pd.DataFrame({
        "茨城県": ["水戸市", "日立市"], "人口": [200000, 100000], "全年代男女転出数": [6000, 2000],
        "15～39才男性転出数": [2200, 1100], "15～39才女性転出数": [1800, 400], "15～39才男女転出数": [4000, 1500],
    })
    with_sheet = ToolDispatcher(snapshot, context, simulation_result=None, migration_sheet=migration_sheet)
    without_sheet = ToolDispatcher(snapshot, context, simulation_result=None)

    result = with_sheet.dispatch("get_overview_migration", {"region": "水戸市"})
    assert result["data"][0]["total_outflow_count"] == 6000
    assert any("転出先" in item for item in result["limitations"])
    missing = without_sheet.dispatch("get_overview_migration", {"region": "水戸市"})
    assert missing["error"]["code"] == "tool_unavailable"
    assert "県外転出状況" in missing["error"]["message"]


def test_overview_pyramid_and_cause_tools_read_the_sheets_given_to_the_dispatcher() -> None:
    cause = pd.DataFrame({"市町村": ["水戸市", "日立市", "つくば市", "土浦市"], "財政力指数": [0.8, 0.6, 1.0, 0.6]})
    snapshot = AnalysisSnapshot(fixed_overview_dataframe(), cause, None, None, {}, None)
    context = {"screen": "overview", "region": "水戸市"}
    pyramid = pd.DataFrame({"茨城県": ["水戸市", "水戸市"], "性別": ["男", "女"], "年齢層": [70, 70], "人口": [30, 50]})
    with_sheets = ToolDispatcher(snapshot, context, simulation_result=None,
                                 sheet_names=FIXED_OVERVIEW_SHEET_NAMES, pyramid_sheet=pyramid)
    without_sheets = ToolDispatcher(AnalysisSnapshot(fixed_overview_dataframe(), None, None, None, {}, None),
                                    context, simulation_result=None)

    result = with_sheets.dispatch("get_overview_population_pyramid", {"region": "水戸市"})
    assert result["data"][0]["total_population"] == 80
    assert any("一致しない" in item for item in result["limitations"])
    ranking = with_sheets.dispatch("get_overview_feature_ranking", {"region": "水戸市", "feature": "財政力指数"})
    assert [item["region"] for item in ranking["data"]][:2] == ["つくば市", "水戸市"]
    assert any("因果" in item for item in ranking["limitations"])
    features = with_sheets.dispatch("get_overview_cause_features", {"region": "水戸市"})
    assert any(item["feature"] == "財政力指数" for item in features["data"])
    assert any("分母" in item for item in features["limitations"])
    missing = without_sheets.dispatch("get_overview_population_pyramid", {"region": "水戸市"})
    assert missing["error"]["code"] == "tool_unavailable"
    assert "人口ピラミッド" in missing["error"]["message"]
    missing = without_sheets.dispatch("get_overview_cause_features", {"region": "水戸市"})
    assert "想定される原因" in missing["error"]["message"]


def test_overview_region_metric_points_cause_metrics_to_the_cause_tools() -> None:
    cause = pd.DataFrame({"市町村": ["水戸市", "日立市"], "生活保護被保護実人員（千人当たり）": [19.3, 9.2]})
    snapshot = AnalysisSnapshot(fixed_overview_dataframe(), cause, None, None, {}, None)
    dispatcher = ToolDispatcher(snapshot, {"screen": "overview", "region": "水戸市"}, simulation_result=None,
                                sheet_names=FIXED_OVERVIEW_SHEET_NAMES)

    result = dispatcher.dispatch("get_overview_region_metric",
                                 {"region": "水戸市", "metric": "生活保護被保護実人員（千人当たり）"})

    assert result["error"]["code"] == "tool_unavailable"
    assert "get_overview_cause_features" in result["error"]["message"]
