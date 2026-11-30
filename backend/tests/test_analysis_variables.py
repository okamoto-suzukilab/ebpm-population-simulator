import pandas as pd

from app.services.analysis.analysis_variables import list_analysis_variable_columns

TARGET_RATES = ["人口増減率", "社会増減率", "自然増減率", "転入率", "転出率", "出生率", "死亡率"]


def test_variable_columns_include_target_rates_and_explanatory_columns_without_region_column():
    columns = list_analysis_variable_columns(pd.DataFrame({"市町村": ["A市"], "有効求人倍率": [1.2]}))

    assert columns == [*TARGET_RATES, "有効求人倍率"]


def test_variable_columns_without_explanatory_sheet_are_target_rates_only():
    assert list_analysis_variable_columns(None) == TARGET_RATES
