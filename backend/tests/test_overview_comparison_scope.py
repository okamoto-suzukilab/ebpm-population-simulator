from unittest.mock import patch

import pandas as pd

from app.services.analysis import overview_explanation
from app.services.analysis.overview import build_cause_features, build_region_overview, count_named_regions


def _population_sheet(region_count: int, region_prefix: str = "地域") -> pd.DataFrame:
    # 死亡数を人口と同じ比率で増やすと死亡率が全地域で同じ値になり、偏差値が計算されない（標準偏差 0）ので、増え方を変える。
    return pd.DataFrame({
        "市町村": [f"{region_prefix}{index}" for index in range(region_count)],
        "人口": [10000 + index * 100 for index in range(region_count)],
        "死亡数": [100 + index * 2 for index in range(region_count)],
        "人口増減数": [-10 - index for index in range(region_count)],
    })


def _cause_sheet(region_count: int, region_prefix: str = "地域") -> pd.DataFrame:
    return pd.DataFrame({
        "市町村": [f"{region_prefix}{index}" for index in range(region_count)],
        "財政力指数": [0.3 + index * 0.01 for index in range(region_count)],
    })


def _sheet_with_missing_death_count() -> pd.DataFrame:
    sheet = _population_sheet(44).astype({"死亡数": float})
    sheet.loc[sheet["市町村"] == "地域5", "死亡数"] = float("nan")
    return sheet


def _overview_prompts(population_sheet, region, compare_region=None, cause_sheet=None, migration=None):
    region_overview = build_region_overview(population_sheet, region, compare_region)
    causes = None if cause_sheet is None else build_cause_features(population_sheet, cause_sheet, region)
    with patch.object(overview_explanation, "chat_completion", return_value="解説") as completion:
        overview_explanation.generate_overview_explanation("sk-test", region_overview, causes, migration)
    kwargs = completion.call_args.kwargs
    return kwargs["user_prompt"], kwargs["prompt"].system_prompt


def _metric(region_overview: dict, name: str) -> dict:
    return next(metric for metric in region_overview["metrics"] if metric["metric"] == name)


def test_count_named_regions_counts_rows_whose_region_name_is_not_missing():
    sheet = pd.DataFrame({"市町村": ["A市", "B町", None, "C村"], "人口": [1, 2, 3, 4]})

    assert count_named_regions(sheet, "市町村") == 3


def test_region_overview_reports_region_count_and_valid_count_of_each_metric():
    complete = build_region_overview(_population_sheet(44), "地域0")
    with_missing = build_region_overview(_sheet_with_missing_death_count(), "地域0")

    assert complete["region_count"] == 44
    assert _metric(complete, "死亡率")["valid_region_count"] == 44
    assert with_missing["region_count"] == 44
    assert _metric(with_missing, "死亡率")["valid_region_count"] == 43


def test_cause_features_report_region_count_of_each_sheet():
    causes = build_cause_features(_population_sheet(44), _cause_sheet(40), "地域0")

    assert causes["target_region_count"] == 44
    assert causes["explanatory_region_count"] == 40


def test_overview_prompt_states_comparison_scope_of_44_regions():
    user_prompt, _ = _overview_prompts(_population_sheet(44), "地域0")

    assert "読み込みデータに含まれる44地域の中での値" in user_prompt
    assert "単純平均で、県全体の値や全国の値ではない" in user_prompt
    assert "『比較の範囲：読み込みデータに含まれる44地域』の1行" in user_prompt
    assert "順位=k/mは、その指標を計算できたm地域の中でk位" in user_prompt


def test_overview_prompt_writes_rank_with_denominator_and_deviation_score():
    user_prompt, _ = _overview_prompts(_population_sheet(44), "地域0")

    assert "順位=1/44 偏差値=69.04" in user_prompt
    assert "順位=44/44 偏差値=30.96" in user_prompt
    assert "z=" not in user_prompt


def test_overview_prompt_states_region_count_in_cause_and_migration_sections():
    migration = {
        "selected": {
            "total_rank": 3,
            "total_count": 44,
            "total_migration_rate": 0.02,
            "young_rank": 5,
            "young_migration_rate": 0.01,
        }
    }

    same_counts_prompt, _ = _overview_prompts(
        _population_sheet(44), "地域0", cause_sheet=_cause_sheet(44), migration=migration
    )
    different_counts_prompt, _ = _overview_prompts(_population_sheet(44), "地域0", cause_sheet=_cause_sheet(40))

    assert "※平均とZ-scoreは、読み込みデータに含まれる44地域の中での値（平均は単純平均）。" in same_counts_prompt
    assert "※順位は、読み込みデータに含まれる44地域の中での順位。" in same_counts_prompt
    assert "目的変数（人口関係データ）は読み込みデータに含まれる44地域" in different_counts_prompt
    assert "説明変数（想定される原因）は読み込みデータに含まれる40地域" in different_counts_prompt


def test_overview_prompt_marks_only_metric_with_missing_values_with_valid_count():
    user_prompt, _ = _overview_prompts(_sheet_with_missing_death_count(), "地域0")
    lines = user_prompt.splitlines()
    death_rate_line = next(line for line in lines if line.startswith("・死亡率:"))
    population_change_line = next(line for line in lines if line.startswith("・人口増減率:"))

    assert death_rate_line.startswith("・死亡率: (n=43) 値=")
    assert "順位=43/43" in death_rate_line
    assert population_change_line.startswith("・人口増減率: 値=")
    assert "順位=1/44" in population_change_line


def test_overview_prompt_marks_cause_feature_with_missing_values_against_its_own_sheet():
    cause_sheet = _cause_sheet(44)
    cause_sheet.loc[cause_sheet["市町村"] == "地域5", "財政力指数"] = float("nan")

    user_prompt, _ = _overview_prompts(_population_sheet(40), "地域0", cause_sheet=cause_sheet)
    lines = user_prompt.splitlines()
    cause_line = next(line for line in lines if "財政力指数:" in line)
    target_cause_line = next(line for line in lines if "死亡率: " in line and "Z=" in line)

    assert "財政力指数: (n=43) Z=" in cause_line
    assert "(n=" not in target_cause_line


def test_overview_system_prompt_forbids_comparison_outside_loaded_data():
    _, system_prompt = _overview_prompts(_population_sheet(44), "地域0")

    assert "読み込みデータの外（全国・他の都道府県・県全体の値など）との比較として書かないでください" in system_prompt
    assert "『県平均』『全国平均』と呼ばないでください" in system_prompt
    assert "『比較の範囲：読み込みデータに含まれるN地域』の1行を、見出し記号を付けずにこの表記のまま書いてください" in system_prompt


def test_overview_prompt_names_selected_and_compare_region_without_splitting_characters():
    user_prompt, _ = _overview_prompts(_population_sheet(44), "地域0", compare_region="地域1")

    assert "対象地域: 地域0" in user_prompt
    assert "比較地域: 地域1" in user_prompt
    assert "■ 地域1との比較" in user_prompt
    assert "地, 域" not in user_prompt


def test_overview_prompt_with_47_prefecture_rows_states_47_regions_without_ibaraki():
    user_prompt, system_prompt = _overview_prompts(
        _population_sheet(47, region_prefix="都道府県"),
        "都道府県0",
        cause_sheet=_cause_sheet(47, region_prefix="都道府県"),
    )

    assert "読み込みデータに含まれる47地域" in user_prompt
    for prompt in (user_prompt, system_prompt):
        assert "茨城" not in prompt
        assert "県内" not in prompt


def test_overview_prompt_without_region_count_keeps_previous_rank_format():
    region_overview = {
        "selected_region": "A町",
        "metrics": [
            {"metric": "死亡率", "selected_value": 0.02, "mean": 0.015, "rank": 1, "deviation_score": 70.0}
        ],
    }
    with patch.object(overview_explanation, "chat_completion", return_value="解説") as completion:
        overview_explanation.generate_overview_explanation("sk-test", region_overview)
    user_prompt = completion.call_args.kwargs["user_prompt"]

    assert "順位=1 " in user_prompt
    assert "読み込みデータに含まれる地域の中での値" in user_prompt
