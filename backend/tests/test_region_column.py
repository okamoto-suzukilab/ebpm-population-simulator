import pandas as pd
import pytest

from app.services.analysis.region_column import (
    DEFAULT_REGION_COLUMN,
    align_region_column,
    find_region_column,
    normalize_single_dataframe,
    unify_region_columns,
)


def _cause_sheet(region_header: str) -> pd.DataFrame:
    return pd.DataFrame(
        {
            region_header: ["水戸市", "日立市", "土浦市"],
            "人口": [270000, 170000, 140000],
            "有効求人倍率": [1.2, 1.1, 1.3],
        }
    )


def _target_sheet(region_header: str) -> pd.DataFrame:
    return pd.DataFrame(
        {
            region_header: ["水戸市", "日立市", "土浦市"],
            "転入数": [1000, 800, 700],
        }
    )


def test_find_region_column_accepts_known_headers():
    assert find_region_column(_cause_sheet("茨城県")) == "茨城県"
    assert find_region_column(_cause_sheet("市町村")) == "市町村"
    assert find_region_column(_cause_sheet("自治体名")) == "自治体名"


def test_find_region_column_accepts_blank_header():
    # A1 が空欄の Excel は pandas が "Unnamed: 0" として読み込む
    assert find_region_column(_cause_sheet("Unnamed: 0")) == "Unnamed: 0"


def test_find_region_column_ignores_blank_header_of_numeric_column():
    df = pd.DataFrame({"Unnamed: 0": [1, 2, 3], "市町村名": ["水戸市", "日立市", "土浦市"]})
    assert find_region_column(df) == "市町村名"


def test_find_region_column_raises_when_absent():
    df = pd.DataFrame({"人口": [1, 2], "面積": [3, 4]})
    with pytest.raises(ValueError):
        find_region_column(df)

    assert find_region_column(df, required=False) is None


def test_unify_region_columns_fills_blank_headers():
    sheets = {
        "想定される原因": _cause_sheet("Unnamed: 0"),
        "人口関係データ": _target_sheet("Unnamed: 0"),
    }

    unified = unify_region_columns(sheets)

    for df in unified.values():
        assert DEFAULT_REGION_COLUMN in df.columns
        assert list(df[DEFAULT_REGION_COLUMN]) == ["水戸市", "日立市", "土浦市"]


def test_unify_region_columns_keeps_existing_header_name():
    sheets = {
        "想定される原因": _cause_sheet("茨城県"),
        "人口関係データ": _target_sheet("茨城県"),
    }

    unified = unify_region_columns(sheets)

    assert list(unified["想定される原因"].columns)[0] == "茨城県"
    assert list(unified["人口関係データ"].columns)[0] == "茨城県"


def test_unify_region_columns_aligns_mixed_headers():
    # 原因シートは「茨城県」、目的変数シートは空欄、という混在パターン
    sheets = {
        "想定される原因": _cause_sheet("茨城県"),
        "人口関係データ": _target_sheet("Unnamed: 0"),
        "人口ピラミッド": pd.DataFrame(
            {"市町村名": ["水戸市"], "年齢層": [10], "人口": [100]}
        ),
    }

    unified = unify_region_columns(sheets)

    assert "茨城県" in unified["想定される原因"].columns
    assert "茨城県" in unified["人口関係データ"].columns
    assert "茨城県" in unified["人口ピラミッド"].columns


def test_align_region_column_renames_detected_column():
    df = _target_sheet("Unnamed: 0")
    aligned = align_region_column(df, "茨城県")

    assert "茨城県" in aligned.columns
    assert "Unnamed: 0" not in aligned.columns
    # 元の DataFrame は変更しない
    assert "Unnamed: 0" in df.columns


def test_align_region_column_is_noop_when_already_present():
    df = _target_sheet("市町村")
    assert align_region_column(df, "市町村") is df


def test_normalize_single_dataframe_names_blank_header():
    df = normalize_single_dataframe(_cause_sheet("Unnamed: 0"))
    assert DEFAULT_REGION_COLUMN in df.columns
