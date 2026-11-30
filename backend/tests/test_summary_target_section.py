from unittest.mock import patch

import pandas as pd

from app.services.analysis import summary_explanation
from app.services.analysis.overview import build_region_overview


def _population_sheet(region_count: int = 44) -> pd.DataFrame:
    # 地域0 だけが自然増（出生数が死亡数を上回る）で、ほかは自然減。
    births = [130] + [80 + index for index in range(1, region_count)]
    deaths = [100 + index * 2 for index in range(region_count)]
    return pd.DataFrame({
        "市町村": [f"地域{index}" for index in range(region_count)],
        "人口": [10000 + index * 100 for index in range(region_count)],
        "出生数": births,
        "死亡数": deaths,
        "自然増減数": [birth - death for birth, death in zip(births, deaths)],
        "人口増減数": [-10 - index for index in range(region_count)],
    })


def _summary_prompts(target_overview):
    with patch.object(summary_explanation, "chat_completion", return_value="まとめ") as completion:
        summary_explanation.generate_summary("sk-test", "", "", "地域5", target_overview=target_overview)
    kwargs = completion.call_args.kwargs
    return kwargs["user_prompt"], kwargs["prompt"].system_prompt


def _target_line(user_prompt: str, metric: str) -> str:
    return next(line for line in user_prompt.splitlines() if line.startswith(f"・{metric}: 値="))


def test_summary_prompt_states_natural_decrease_for_negative_natural_change_rate():
    user_prompt, _ = _summary_prompts(build_region_overview(_population_sheet(), "地域5"))

    assert "（マイナス: 自然減（死亡数が出生数を上回る））" in _target_line(user_prompt, "自然増減率")


def test_summary_prompt_states_natural_increase_for_positive_natural_change_rate():
    user_prompt, _ = _summary_prompts(build_region_overview(_population_sheet(), "地域0"))

    assert "（プラス: 自然増（出生数が死亡数を上回る））" in _target_line(user_prompt, "自然増減率")


def test_summary_prompt_states_population_decrease_for_negative_population_change_rate():
    user_prompt, _ = _summary_prompts(build_region_overview(_population_sheet(), "地域5"))

    assert "値=-0.14%（マイナス: 人口が減っている）" in _target_line(user_prompt, "人口増減率")


def test_summary_prompt_states_mean_deviation_rank_and_assessment_of_targets():
    user_prompt, _ = _summary_prompts(build_region_overview(_population_sheet(), "地域5"))
    line = _target_line(user_prompt, "死亡率")

    assert "平均=" in line
    assert "偏差値=" in line
    assert "/44（値の大きい順）" in line
    assert "評価=望ましい側" in line or "評価=望ましくない側" in line


def test_summary_prompt_states_comparison_scope_of_targets():
    user_prompt, _ = _summary_prompts(build_region_overview(_population_sheet(), "地域5"))

    assert "【目的変数の実測値（平均・偏差値・順位は読み込みデータに含まれる44地域の中での値。平均は単純平均）】" in user_prompt
    assert user_prompt.index("【目的変数の実測値") < user_prompt.index("以上の分析内容をもとに")


def test_summary_prompt_without_target_overview_has_no_target_section():
    user_prompt, _ = _summary_prompts(None)

    assert "【目的変数の実測値" not in user_prompt


def test_summary_system_prompt_requires_sign_meaning_and_forbids_unfounded_level():
    _, system_prompt = _summary_prompts(None)

    assert "逆の意味で書かないこと" in system_prompt
    assert "水準の高低や良し悪しを述べないこと" in system_prompt
    assert "各指標の実測値を具体的に示すこと" not in system_prompt


def _route_user_prompt(region: str) -> str:
    from app.api.routes.summary import SummaryRequest, explain_summary
    from app.services import data_processor

    data_processor.store_dataframe(_population_sheet())
    with patch.object(summary_explanation, "chat_completion", return_value="まとめ") as completion:
        response = explain_summary(SummaryRequest(api_key="sk-test", region=region))
    assert response == {"explanation": "まとめ"}
    return completion.call_args.kwargs["user_prompt"]


def test_summary_route_passes_target_overview_of_stored_data():
    user_prompt = _route_user_prompt("地域5")

    assert "（マイナス: 自然減（死亡数が出生数を上回る））" in _target_line(user_prompt, "自然増減率")


def test_summary_route_with_unknown_region_still_generates_summary():
    user_prompt = _route_user_prompt("存在しない市")

    assert "【目的変数の実測値" not in user_prompt
