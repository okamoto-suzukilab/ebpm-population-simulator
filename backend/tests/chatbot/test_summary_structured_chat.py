"""Public behavior of the Summary structured answer orchestrator."""

from __future__ import annotations

import json
from unittest.mock import Mock, patch

import pandas as pd
import pytest

from app.services.chatbot.context import AnalysisSnapshot, context_version_for_snapshot
from app.services.chatbot.summary_structured_chat import generate_summary_structured_answer


def _snapshot(**changes: object) -> AnalysisSnapshot:
    values = {
        "dataframe": pd.DataFrame({"市町村": ["水戸市"], "人口増減率": [-0.1]}),
        "cause_dataframe": None,
        "pca_result": None,
        "pca_components_count": None,
        "pca_labels": {},
        "impact_result": {
            "n_components": 1,
            "targets": {"人口増減率": {"contributions": {
                "labels": ["住宅"], "values": [0.4],
            }}},
            "derived_contributions": {},
        },
    }
    values.update(changes)
    return AnalysisSnapshot(**values)


def _call(snapshot: AnalysisSnapshot, question: str, completion: Mock, **changes: object) -> dict:
    arguments = {
        "api_key": "test-key", "question": question, "snapshot": snapshot,
        "simulation_result": None, "region": "水戸市", "target": "人口増減率",
        "completion": completion,
    }
    arguments.update(changes)
    return generate_summary_structured_answer(**arguments)


def _answer_completion(*, claim: str = "分析結果を確認できます。", invalid: str | None = None) -> Mock:
    def answer(**kwargs: object) -> str:
        request = json.loads(str(kwargs["user_prompt"]))
        fact = request["facts"]["facts"][0]
        claims = [{"text": claim, "fact_ids": [fact["fact_id"]]}]
        if invalid is not None:
            claims.append({"text": invalid, "fact_ids": [fact["fact_id"]]})
        return json.dumps({"context_version": request["facts"]["context_version"],
                           "claims": claims, "caveats": [], "suggested_questions": []})
    return Mock(side_effect=answer)


@pytest.mark.parametrize(("overrides", "region", "target", "code"), (
    ({"dataframe": None}, "水戸市", "人口増減率", "missing_data"),
    ({}, None, "人口増減率", "missing_region"),
    ({"impact_result": None}, "水戸市", "人口増減率", "missing_impact"),
))
def test_preconditions_need_no_llm(overrides: dict, region: str | None,
                                   target: str | None, code: str) -> None:
    completion = Mock(side_effect=AssertionError("LLM must not run"))
    result = _call(_snapshot(**overrides), "結果は？", completion, region=region, target=target)
    assert result["answer_mode"] == "summary_clarification"
    assert result["caveats"] == [code]
    completion.assert_not_called()


def test_missing_impact_still_answers_analysis_status_from_facts() -> None:
    completion = Mock(side_effect=AssertionError("status answer must not call LLM"))
    result = _call(_snapshot(impact_result=None), "どの分析が終わっていますか？", completion)
    assert result["answer_mode"] == "summary_structured"
    assert "重回帰分析：" in result["answer"]
    assert "目的変数〈None〉" not in result["answer"]
    assert len(result["citations"]) == 5
    assert "missing_impact" in result["caveats"]
    completion.assert_not_called()


def test_general_knowledge_precedes_fast_path_without_llm() -> None:
    completion = Mock(side_effect=AssertionError("LLM must not run"))
    result = _call(_snapshot(), "レポートの根拠は？", completion)
    assert result["answer_mode"] == "general_knowledge"
    assert "確認ポイント" in result["answer"]
    completion.assert_not_called()


def test_fast_path_validates_claim_and_marks_partial_sources() -> None:
    snapshot = _snapshot()
    completion = _answer_completion(invalid="住宅を増やせば必ず改善します。")
    result = _call(snapshot, "未確認事項は何ですか？", completion,
                   simulation_result={"context_version": "old", "region": "水戸市", "target": "人口増減率"})
    assert result["answer_mode"] == "summary_structured"
    assert "分析結果を確認できます" in result["answer"]
    assert "必ず改善" not in result["answer"]
    assert "simulation_stale" in result["caveats"]
    assert result["omitted_claim_count"] == 1
    assert result["citations"]
    assert completion.call_count == 1
    request = json.loads(completion.call_args.kwargs["user_prompt"])
    assert set(request) == {"question", "facts", "response_schema"}
    assert "test-key" not in completion.call_args.kwargs["user_prompt"]


def test_goal_path_uses_allow_list_and_single_snapshot() -> None:
    snapshot = _snapshot()
    requests: list[dict] = []

    def completion(**kwargs: object) -> str:
        request = json.loads(str(kwargs["user_prompt"]))
        requests.append(request)
        if "allow_list" in request:
            assert {item["id"] for item in request["allow_list"]["subject_ids"]} == {
                "target:人口増減率", "feature:住宅", "scope:all",
            }
            return json.dumps({"strategy": "factual", "subject_ids": ["target:人口増減率"],
                               "evidence_roles": ["analysis_status"]})
        fact = request["facts"]["facts"][0]
        return json.dumps({"context_version": request["facts"]["context_version"],
                           "claims": [{"text": "分析状態を確認できます。", "fact_ids": [fact["fact_id"]]}]})

    with patch("app.services.chatbot.summary_structured_chat.build_summary_sources",
               wraps=__import__("app.services.chatbot.summary_sources", fromlist=["build_summary_sources"]).build_summary_sources) as build:
        result = _call(snapshot, "分析の状態を教えて", Mock(side_effect=completion))
    assert build.call_count == 1
    assert len(requests) == 1
    assert result["answer_mode"] == "summary_structured"
    assert result["answer"].startswith("〈人口増減率〉について、")


def test_stale_live_version_discards_generated_answer() -> None:
    snapshot = _snapshot()
    result = _call(snapshot, "どの分析が終わっていますか？", _answer_completion(),
                   current_version=lambda: "new-version")
    assert result["caveats"] == ["stale_context"]
    assert "更新された" in result["answer"]


def test_all_claims_rejected_uses_safe_fallback() -> None:
    completion = _answer_completion(claim="住宅を増やせば必ず改善します。")
    result = _call(_snapshot(), "未確認事項は何ですか？", completion)
    assert "必ず改善" not in result["answer"]
    assert result["citations"] == []


@pytest.mark.parametrize("claim", (
    "現状把握の値は9999です。",
    "Overviewの結果を確認できます。",
))
def test_unknown_number_and_internal_screen_name_are_hidden(claim: str) -> None:
    result = _call(_snapshot(), "未確認事項は何ですか？",
                   _answer_completion(claim=claim))
    assert claim not in result["answer"]
    assert result["citations"] == []


def test_completion_failure_returns_safe_fallback() -> None:
    completion = Mock(side_effect=RuntimeError("model unavailable"))
    result = _call(_snapshot(), "未確認事項は何ですか？", completion)
    assert result["answer_mode"] == "summary_structured"
    assert "invalid_structured_answer" in result["caveats"]


def test_snapshot_version_is_returned() -> None:
    snapshot = _snapshot()
    result = _call(snapshot, "レポートの根拠は？", Mock())
    assert result["context_version"] == context_version_for_snapshot(snapshot)


def test_diagnostics_expose_only_execution_metadata() -> None:
    diagnostics: dict[str, object] = {}
    _call(_snapshot(), "どの分析が終わっていますか？", _answer_completion(),
          diagnostics=diagnostics)
    assert diagnostics["planner_strategy"] == "fast_path"
    assert diagnostics["capability_names"] == ("get_summary_analysis_status",)
    assert diagnostics["fact_ids"]
    assert "test-key" not in str(diagnostics)


@pytest.mark.parametrize(("simulation_change", "expected_text", "reason"), (
    ({}, "シミュレーション：結果を確認できます。", None),
    ({"context_version": "old"}, "シミュレーション：結果が現在のデータと一致しません。", "simulation_stale"),
    ({"region": "日立市"}, "シミュレーション：結果の地域または目的変数が一致しません。", "simulation_region_mismatch"),
))
def test_status_answer_uses_five_facts_without_answer_llm(
    simulation_change: dict, expected_text: str, reason: str | None,
) -> None:
    snapshot = _snapshot(
        pca_result={"components": []},
        cause_dataframe=pd.DataFrame({"市町村": ["水戸市"], "住宅": [1.0]}),
    )
    simulation = {"context_version": context_version_for_snapshot(snapshot),
                  "region": "水戸市", "target": "人口増減率"} | simulation_change
    completion = Mock(side_effect=AssertionError("status answer must not call LLM"))
    result = _call(snapshot, "どの分析が終わっていますか？", completion,
                   simulation_result=simulation,
                   current_version=lambda: context_version_for_snapshot(snapshot))
    assert result["answer_mode"] == "summary_structured"
    assert result["answer"].startswith("水戸市・目的変数〈人口増減率〉の分析状態：")
    assert expected_text in result["answer"]
    assert len(result["citations"]) == 5
    assert all(citation["id"].startswith("summary:") for citation in result["citations"])
    assert (reason in result["caveats"]) if reason else ("simulation_stale" not in result["caveats"])
    completion.assert_not_called()


def test_status_answer_preserves_missing_source_and_cross_screen_header() -> None:
    completion = Mock(side_effect=AssertionError("status answer must not call LLM"))
    result = _call(_snapshot(), "どの分析が終わっていますか？", completion,
                   cross_screen_from="twodmap", referenced_screens=("impact",))
    assert result["answer_mode"] == "cross_screen_structured"
    assert result["answer"].startswith("（4象限分析タブから、重回帰分析の結果とあわせて回答します）\n")
    assert "主成分分析：現在の条件では利用できません" in result["answer"]
    assert {"missing_pca", "missing_simulation"}.issubset(result["caveats"])
    assert len(result["citations"]) == 5
    completion.assert_not_called()
