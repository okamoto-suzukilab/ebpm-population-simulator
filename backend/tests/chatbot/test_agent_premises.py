from __future__ import annotations

import json
from contextlib import ExitStack
from types import SimpleNamespace
from unittest.mock import Mock, patch

import pandas as pd

from app.services.chatbot.agent import prompt, runner
from app.services.chatbot.agent.premise_attachment import VariablePremiseAttacher
from app.services.chatbot.context import AnalysisSnapshot
from app.services.variable_premises import (
    DENOMINATOR_EFFECT_NOTE,
    PREMISE_READING_RULES,
    load_variable_premises,
    parse_variable_premises,
)

FINAL = {"answer": "回答します。", "answer_mode": "agent", "suggested_questions": []}


def _reply(data: dict):
    return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(
        content=json.dumps(data, ensure_ascii=False), tool_calls=None,
    ))])


def _tool_reply(name: str):
    call = SimpleNamespace(id="call-1", function=SimpleNamespace(name=name, arguments="{}"))
    return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content=None, tool_calls=[call]))])


def _snapshot(cause_dataframe=None):
    return AnalysisSnapshot(None, cause_dataframe, None, None, {}, None)


def _answer(message, *, replies=None, history=None, tool_result=None, cause_dataframe=None):
    client = Mock()
    client.chat.completions.create.side_effect = replies or [_reply(FINAL)]
    with ExitStack() as stack:
        stack.enter_context(patch.object(runner, "OpenAI", return_value=client))
        stack.enter_context(
            patch.object(runner, "snapshot_analysis_state", return_value=_snapshot(cause_dataframe))
        )
        stack.enter_context(patch.object(runner, "get_stored_simulation_result", return_value=None))
        stack.enter_context(patch.object(runner, "get_sheet_names", return_value=[]))
        if tool_result is not None:
            dispatcher = Mock()
            dispatcher.dispatch.return_value = tool_result
            stack.enter_context(patch.object(runner, "ToolDispatcher", return_value=dispatcher))
        runner.answer_with_agent(api_key="secret", message=message, history=history)
    return client.chat.completions.create.call_args.kwargs["messages"]


def _current_question(messages):
    return next(m["content"] for m in messages if m["role"] == "user" and "質問:" in m["content"])


def _tool_contents(messages):
    return [json.loads(m["content"]) for m in messages if m["role"] == "tool"]


def test_question_mentioning_variable_carries_its_premise():
    messages = _answer("水戸市の死亡率が高いのは強みですか？")

    assert "小さいほど望ましい" in _current_question(messages)


def test_tool_result_mentioning_variable_carries_its_premise():
    messages = _answer(
        "分析結果は？",
        replies=[_tool_reply("get_impact_target_summary"), _reply(FINAL)],
        tool_result={"data": {"target": "転出率"}},
    )

    (tool_content,) = _tool_contents(messages)
    assert tool_content["variable_premises"][0]["変数"] == "転出率"


def test_variable_mentioned_only_in_history_carries_its_premise():
    history = [
        {"role": "user", "content": "wellbeing_主観と客観のギャップとは？"},
        {"role": "assistant", "content": "客観と主観の差です。"},
    ]

    messages = _answer("それが大きいのは良いことですか？", history=history)

    question = _current_question(messages)
    assert "wellbeing_主観と客観のギャップ" in question
    assert "小さいほど望ましい" in question


def test_history_beyond_last_six_turns_is_not_scanned():
    history = [{"role": "user", "content": "死亡率は？"}] + [
        {"role": "assistant" if index % 2 == 0 else "user", "content": "了解です。"} for index in range(6)
    ]

    messages = _answer("ほかには？", history=history)

    assert "死亡率" not in _current_question(messages)


def test_unknown_data_column_is_attached_as_undetermined():
    cause_dataframe = pd.DataFrame({"市町村": ["A市"], "有効求人倍率": [1.2]})

    messages = _answer("有効求人倍率が高いのは良いことですか？", cause_dataframe=cause_dataframe)

    question = _current_question(messages)
    assert '"変数": "有効求人倍率"' in question
    assert "一概に言えない" in question


def test_premise_already_given_in_question_is_not_repeated_in_tool_result():
    messages = _answer(
        "転出率の分析結果は？",
        replies=[_tool_reply("get_impact_target_summary"), _reply(FINAL)],
        tool_result={"data": {"target": "転出率"}},
    )

    (tool_content,) = _tool_contents(messages)
    assert "variable_premises" not in tool_content


def test_tool_error_carries_no_premise():
    messages = _answer(
        "分析結果は？",
        replies=[_tool_reply("get_impact_target_summary"), _reply(FINAL)],
        tool_result={"error": {"code": "not_ready", "message": "転出率はまだありません。"}},
    )

    (tool_content,) = _tool_contents(messages)
    assert "variable_premises" not in tool_content


def test_number_quoted_from_question_premise_is_not_flagged_as_unsupported():
    quoting = {**FINAL, "answer": "一般病院数は人口10万人当たりの病院数です。"}

    messages = _answer("一般病院数の定義は？", replies=[_reply(quoting), _reply(FINAL)])

    assert not any("根拠にありません" in m["content"] for m in messages if m["role"] == "user")


def test_system_prompt_requires_following_variable_premises():
    assert "variable_premises" in prompt.SYSTEM_PROMPT
    assert PREMISE_READING_RULES in prompt.SYSTEM_PROMPT


SAMPLE = """# 前提

## 転出率
- 定義: 転出数を人口で割った値。
- 望ましい向き: 小さいほど望ましい

## 住宅地価
- 定義: 公示地価の中央値。
- 望ましい向き: 一概に言えない
- 解釈上の注意: 高低に良し悪しはない。
"""


def test_attacher_returns_each_premise_only_once_per_answer():
    attacher = VariablePremiseAttacher(parse_variable_premises(SAMPLE))

    first = attacher.collect_unattached_premises("転出率は？")
    second = attacher.collect_unattached_premises("転出率と住宅地価は？")

    assert [fact["変数"] for fact in first] == ["転出率"]
    assert [fact["変数"] for fact in second] == ["住宅地価"]


def test_fact_omits_caution_when_premise_has_none():
    (fact,) = VariablePremiseAttacher(parse_variable_premises(SAMPLE)).collect_unattached_premises("転出率")

    assert "解釈上の注意" not in fact


def test_attacher_returns_unknown_data_column_as_undetermined_fact():
    attacher = VariablePremiseAttacher(parse_variable_premises(SAMPLE), ["有効求人倍率"])

    (fact,) = attacher.collect_unattached_premises("有効求人倍率は？")

    assert fact == {
        "変数": "有効求人倍率",
        "望ましい向き": "一概に言えない",
        "注記": "分析の前提に定義がない変数。良し悪しを推測しない。",
    }


def test_tool_coefficient_against_desirable_direction_is_flagged_as_conflict():
    rows = [
        {"target": "人口増減率", "feature": "一般病院数（10万人当たり）", "coefficient": -0.054},
        {"target": "人口増減率", "feature": "財政力指数", "coefficient": 0.03},
    ]

    messages = _answer(
        "分析結果は？",
        replies=[_tool_reply("get_impact_top_coefficients"), _reply(FINAL)],
        tool_result={"data": rows},
    )

    (tool_content,) = _tool_contents(messages)
    assert [conflict["説明変数"] for conflict in tool_content["direction_conflicts"]] == [
        "一般病院数（10万人当たり）"
    ]


def test_tool_result_without_conflicting_coefficient_carries_no_conflict():
    messages = _answer(
        "分析結果は？",
        replies=[_tool_reply("get_impact_top_coefficients"), _reply(FINAL)],
        tool_result={"data": [{"target": "人口増減率", "feature": "財政力指数", "coefficient": 0.03}]},
    )

    (tool_content,) = _tool_contents(messages)
    assert "direction_conflicts" not in tool_content


def test_system_prompt_requires_following_direction_conflicts():
    assert "direction_conflicts" in prompt.SYSTEM_PROMPT


def test_twodmap_point_against_desirable_direction_is_flagged_as_conflict():
    point = {"target": "人口増減率", "feature": "一般病院数（10万人当たり）", "x": 1.3, "y": -0.054}

    messages = _answer(
        "4象限の結果は？",
        replies=[_tool_reply("get_twodmap_quadrant_points"), _reply(FINAL)],
        tool_result={"data": [point]},
    )

    (tool_content,) = _tool_contents(messages)
    assert tool_content["direction_conflicts"][0]["説明変数"] == "一般病院数（10万人当たり）"



def test_fact_carries_denominator_effect_note():
    attacher = VariablePremiseAttacher(load_variable_premises())

    (fact,) = attacher.collect_unattached_premises("鉄道駅数(人口十万人あたり)は？")

    assert fact["分母効果"] == DENOMINATOR_EFFECT_NOTE


def test_fact_without_denominator_effect_has_no_such_key():
    (fact,) = VariablePremiseAttacher(parse_variable_premises(SAMPLE)).collect_unattached_premises("転出率")

    assert "分母効果" not in fact


def test_system_prompt_requires_reading_denominator_effect():
    assert "『分母効果』がある変数" in prompt.SYSTEM_PROMPT
