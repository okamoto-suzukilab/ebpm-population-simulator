"""Home 画面用: 目的変数との相関行列と散布図データを計算するサービス。

- 説明変数同士の散布図          -> compute_scatter
- 説明変数 × 目的変数(率)の相関  -> compute_target_correlation
- 説明変数 × 目的変数(率)の散布図 -> compute_target_scatter

各散布図の点には地域名 (region) と「ISO 方位角カラー」(color) を付与する。
方位角カラーは、各点を (x, y) の重心からの角度で色相に割り当てることで、
散布図上での方向ごとに色が変わるようにしたもの。
"""

from __future__ import annotations

import colorsys
import math

import pandas as pd

from app.services.analysis.overview import (
    TARGET_RATE_COLUMN_ORDER,
    add_target_rate_columns,
    _find_region_column,
    _to_number_if_possible,
)
from app.services.analysis.pca import prepare_pca_dataframe
from app.services.data_processor import get_stored_dataframe, get_stored_sheets


def _get_explanatory_df() -> pd.DataFrame:
    """説明変数シート（想定される原因）。無ければメインデータにフォールバック。"""
    df = get_stored_sheets("想定される原因")
    if df is None:
        df = get_stored_dataframe()
    if df is None:
        raise ValueError("データが見つかりません。まずはファイルをアップロードしてください。")
    return df


def _get_target_df() -> pd.DataFrame:
    """目的変数シート（人口関係データ）。"""
    df = get_stored_sheets("人口関係データ")
    if df is None:
        raise ValueError(
            "目的変数シート（人口関係データ）が見つかりません。"
            "目的変数との相関にはこのシートが必要です。"
        )
    return df


def _azimuth_colors(xs: list[float], ys: list[float]) -> list[str]:
    """各点を重心からの方位角で色相に割り当て、#rrggbb を返す。"""
    n = len(xs)
    if n == 0:
        return []

    mean_x = sum(xs) / n
    mean_y = sum(ys) / n

    # スケール差で方位が偏らないよう、各軸の広がりで正規化する
    def _spread(values: list[float], mean: float) -> float:
        var = sum((v - mean) ** 2 for v in values) / n
        return math.sqrt(var) or 1.0

    sx = _spread(xs, mean_x)
    sy = _spread(ys, mean_y)

    colors: list[str] = []
    for x, y in zip(xs, ys):
        angle = math.atan2((y - mean_y) / sy, (x - mean_x) / sx)  # -pi..pi
        hue = (math.degrees(angle) % 360) / 360.0
        r, g, b = colorsys.hsv_to_rgb(hue, 0.65, 0.85)
        colors.append(f"#{int(r * 255):02x}{int(g * 255):02x}{int(b * 255):02x}")
    return colors


def _build_scatter_payload(
    df: pd.DataFrame, region_col: str, col_x: str, col_y: str
) -> dict:
    xs = df[col_x].astype(float).tolist()
    ys = df[col_y].astype(float).tolist()
    regions = df[region_col].astype(str).tolist()
    colors = _azimuth_colors(xs, ys)

    data = [
        {"x": x, "y": y, "region": region, "color": color}
        for x, y, region, color in zip(xs, ys, regions, colors)
    ]
    return {"col_x": col_x, "col_y": col_y, "data": data}


def compute_scatter(col_x: str, col_y: str) -> dict:
    """説明変数同士の散布図データ。"""
    df = _get_explanatory_df()
    analysis_df, region_col, numeric_cols = prepare_pca_dataframe(df)

    for col in (col_x, col_y):
        if col not in numeric_cols:
            raise ValueError(f"列が見つかりません: {col}")

    return _build_scatter_payload(analysis_df, region_col, col_x, col_y)


def _build_target_merged() -> tuple[pd.DataFrame, str, list[str], list[str]]:
    """説明変数シートと目的変数(率)シートを地域で結合した DataFrame を返す。

    戻り値: (merged_df, region_col, explanatory_cols, target_cols)
    """
    expl_df = _get_explanatory_df()
    target_df = _get_target_df()

    # 説明変数側: 数値列を抽出
    expl_analysis, expl_region_col, expl_cols = prepare_pca_dataframe(expl_df)

    # 目的変数側: 率列を生成し、存在する率列のみを固定順で採用
    target_rates = add_target_rate_columns(target_df)
    target_region_col = _find_region_column(target_rates)
    target_cols = [c for c in TARGET_RATE_COLUMN_ORDER if c in target_rates.columns]
    if not target_cols:
        raise ValueError("目的変数（率）の列が計算できませんでした。人口・各種数の列を確認してください。")

    target_numeric = target_rates[[target_region_col] + target_cols].copy()
    for col in target_cols:
        target_numeric[col] = _to_number_if_possible(target_numeric[col])

    # 地域キーを共通名に揃えて結合
    left = expl_analysis[[expl_region_col] + expl_cols].copy()
    left[expl_region_col] = left[expl_region_col].astype(str).str.strip()
    right = target_numeric.copy()
    right[target_region_col] = right[target_region_col].astype(str).str.strip()

    merged = left.merge(
        right,
        left_on=expl_region_col,
        right_on=target_region_col,
        how="inner",
        suffixes=("", "_target"),
    )
    merged = merged.dropna(subset=expl_cols + target_cols)
    if merged.empty:
        raise ValueError("説明変数と目的変数を結合できる地域がありませんでした。")

    return merged, expl_region_col, expl_cols, target_cols


def compute_target_correlation() -> dict:
    """説明変数(行) × 目的変数 率(列) の相関行列。"""
    merged, _region_col, expl_cols, target_cols = _build_target_merged()

    corr = merged[expl_cols + target_cols].corr(method="pearson")

    matrix = [
        [
            None if pd.isna(corr.loc[ex, tg]) else float(corr.loc[ex, tg])
            for tg in target_cols
        ]
        for ex in expl_cols
    ]

    return {"row_labels": expl_cols, "col_labels": target_cols, "matrix": matrix}


def compute_target_scatter(col_x: str, col_y: str) -> dict:
    """説明変数 (col_x) × 目的変数 率 (col_y) の散布図データ。"""
    merged, region_col, expl_cols, target_cols = _build_target_merged()

    if col_x not in expl_cols:
        raise ValueError(f"説明変数の列が見つかりません: {col_x}")
    if col_y not in target_cols:
        raise ValueError(f"目的変数（率）の列が見つかりません: {col_y}")

    return _build_scatter_payload(merged, region_col, col_x, col_y)
