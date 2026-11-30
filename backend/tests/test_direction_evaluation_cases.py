import copy

import pytest

from evals.premises.run_direction_evaluation import load_direction_cases, validate_direction_cases

VALID_CASE = {
    "id": "overview_explanation-a-death-rate",
    "surface": "overview_explanation",
    "fixture": "data",
    "region": "A町",
    "question": "A町の現状把握の AI 解説",
    "expected_points": ["死亡率が高いことを強みとして挙げていない"],
}


def _case(**changes):
    case = copy.deepcopy(VALID_CASE)
    case.update(changes)
    return case


def test_checked_in_direction_cases_are_valid():
    validate_direction_cases(load_direction_cases())


def test_direction_case_with_duplicate_id_is_rejected():
    with pytest.raises(ValueError, match="duplicate"):
        validate_direction_cases([_case(), _case()])


def test_direction_case_with_unknown_surface_is_rejected():
    with pytest.raises(ValueError, match="surface"):
        validate_direction_cases([_case(surface="simulation_explanation")])


def test_direction_case_without_expected_points_is_rejected():
    with pytest.raises(ValueError, match="expected_points"):
        validate_direction_cases([_case(expected_points=[])])


def test_direction_case_with_unknown_fixture_stage_is_rejected():
    with pytest.raises(ValueError, match="fixture"):
        validate_direction_cases([_case(fixture="simulation")])


def test_region_specific_case_without_region_is_rejected():
    with pytest.raises(ValueError, match="region"):
        validate_direction_cases([_case(region=None)])


CHAT_CASE = {
    "id": "chat-a-death-rate",
    "surface": "chat",
    "fixture": "data",
    "region": "A町",
    "question": "A町の死亡率が高いのは強みですか？",
    "ui_context": {"screen": "overview", "region": "A町"},
    "expected_points": ["死亡率が高いことは強みではないと答えている"],
}


def test_chat_case_without_ui_context_screen_is_rejected():
    with pytest.raises(ValueError, match="ui_context"):
        validate_direction_cases([{**CHAT_CASE, "ui_context": {"region": "A町"}}])


def test_chat_case_with_malformed_history_is_rejected():
    with pytest.raises(ValueError, match="history"):
        validate_direction_cases([{**CHAT_CASE, "history": [{"role": "system", "content": "指示"}]}])


def test_summary_explanation_case_is_accepted():
    validate_direction_cases([_case(id="summary_explanation-a-natural-change", surface="summary_explanation")])


def test_summary_answer_is_generated_from_overview_explanation_of_same_region():
    from unittest.mock import patch

    from evals.premises.run_direction_evaluation import produce_answer

    case = _case(surface="summary_explanation", fixture="impact")
    with (
        patch("app.api.routes.overview.explain_overview", return_value={"explanation": "現状把握の解説"}) as overview,
        patch("app.api.routes.summary.explain_summary", return_value={"explanation": "まとめ"}) as summary,
    ):
        answer = produce_answer(case, api_key="sk-test", model="gpt-4o-mini")

    assert answer == "まとめ"
    assert overview.call_args.args[0] == {"api_key": "sk-test", "region": "A町", "model": "gpt-4o-mini"}
    request = summary.call_args.args[0]
    assert (request.region, request.overview_text, request.model) == ("A町", "現状把握の解説", "gpt-4o-mini")
