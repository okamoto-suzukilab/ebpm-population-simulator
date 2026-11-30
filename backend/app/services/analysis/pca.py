from __future__ import annotations

import math

import pandas as pd
import numpy as np
from sklearn.decomposition import PCA 
from sklearn.preprocessing import StandardScaler


# REGION_COLUMNS_CANDIDATES は既存の参照互換のため再エクスポートしている
from app.services.analysis.region_column import (  # noqa: F401
    REGION_COLUMN_CANDIDATES as REGION_COLUMNS_CANDIDATES,
    find_region_column as _find_region_column_impl,
)


def find_region_column(df: pd.DataFrame) -> str:
    # 見出しが空欄（Unnamed: 0）でも検出できるよう region_column に委譲する
    return _find_region_column_impl(df, required=True)

def to_number_if_possible(series: pd.Series) -> pd.Series:
    if pd.api.types.is_numeric_dtype(series):
        return series
    
    cleaned = (
        series.astype(str)
        .str.replace(",", "", regex=False)
        .str.replace("%", "", regex=False)
        .str.strip()
    )

    return pd.to_numeric(cleaned, errors="coerce")

def prepare_pca_dataframe(df: pd.DataFrame) -> tuple[pd.DataFrame, str, list[str]]:

    region_col = find_region_column(df)

    working_df = df.copy()
    for col in working_df.columns:
        if col == region_col:
            continue
        working_df[col] = to_number_if_possible(working_df[col])

    numeric_columns = [
        col 
        for col in working_df.columns
        if col != region_col and pd.api.types.is_numeric_dtype(working_df[col])
    ]

    if len(numeric_columns) < 2:
        raise ValueError("PCAに必要な数値カラムが不足しています")
    
    analysis_df = working_df[[region_col] + numeric_columns].dropna()

    if analysis_df.empty:
        raise ValueError("PCAに使用できる行がありません。")
    
    return analysis_df, region_col, numeric_columns

def run_pca(df: pd.DataFrame) -> dict:
    analysis_df, region_col, numeric_columns = prepare_pca_dataframe(df)

    x = analysis_df[numeric_columns].values

    scaler = StandardScaler()
    x_scaled = scaler.fit_transform(x)

    pca = PCA()
    scores = pca.fit_transform(x_scaled)

    explained_variance_ratio = pca.explained_variance_ratio_.tolist()
    explained_variance = pca.explained_variance_.tolist()

    cumulative = []
    total = 0
    for value in explained_variance_ratio:
        total += value
        cumulative.append(total)

    return {
        "region_column": region_col,
        "regions": analysis_df[region_col].astype(str).tolist(),
        "columns": numeric_columns,
        "scores": scores.tolist(),
        "components": pca.components_.tolist(),
        "explained_variance_ratio": explained_variance_ratio,
        "explained_variance": explained_variance,
        "cumulative_explained_variance": cumulative,
        "n_samples": int(analysis_df.shape[0]),
        "n_features": int(len(numeric_columns)),
        "standardized_means": scaler.mean_.tolist(),
        "standardized_scales": scaler.scale_.tolist(),
    }
def compute_pc_deviation_scores(
    scores: list[list[float]],
    regions: list[str],
    n_components: int,
) -> dict:
    
    if n_components < 1:
        raise ValueError("n_componentsは1以上でなければなりません。")
    
    arr = np.asarray(scores, dtype=float)
    if arr.ndim != 2:
        raise ValueError("scoresは2次元の数値配列でなければなりません。")
    if n_components > arr.shape[1]:
        raise ValueError("n_componentsはscoresの次元数以下でなければなりません。")
    if len(regions) != arr.shape[0]:
        raise ValueError("regionsの数はscoresの行数と一致しなければなりません。")

    target = arr[:, :n_components]
    mean = target.mean(axis=0)
    std = target.std(axis=0, ddof = 0)
    safe_std = np.where(std == 0, 1.0, std)
    deviation = 50 + 10 * (target - mean) / safe_std
    deviation = np.where(std == 0, 50.0, deviation)

    return {
        "regions": regions,
        "deviation_scores": deviation.tolist(),
    }


def compute_pc_breakdown(
    region: str,
    pc_index: int,
    loading_threshold: float = 0.0,
) -> dict:
    """指定した主成分の内訳（変数ごとの混合比率 loading と地域の標準化値）を返す。

    - loading    : 選択した主成分における各変数の混合比率（成分ベクトルの要素）
    - std_value  : 選択地域における各変数の標準化値 (z スコア)
    - rank       : その変数について選択地域が全市町村中で何位か（値の降順, 1 = 最大）
    """
    from app.services.data_processor import (
        get_stored_dataframe,
        get_stored_pca_result,
        get_stored_sheets,
    )

    result = get_stored_pca_result()
    if result is None:
        raise ValueError("PCAの結果が見つかりません。先にPCAを実行してください。")

    components = result.get("components") or []
    columns = result.get("columns") or []
    if pc_index < 0 or pc_index >= len(components):
        raise ValueError("pc_indexが範囲外です。")
    component = components[pc_index]

    sheet = get_stored_sheets("想定される原因")
    if sheet is None:
        sheet = get_stored_dataframe()
    if sheet is None:
        raise ValueError("データが見つかりません。まずはファイルをアップロードしてください。")

    analysis_df, region_col, _numeric_cols = prepare_pca_dataframe(sheet)
    region_series = analysis_df[region_col].astype(str)
    if region not in set(region_series):
        raise ValueError(f"{region}がデータに見つかりません。")

    mask = region_series == region
    n_total = int(len(analysis_df))

    entries = []
    for col, loading in zip(columns, component):
        if abs(float(loading)) < loading_threshold:
            continue
        if col not in analysis_df.columns:
            continue

        series = analysis_df[col]
        mean = series.mean()
        std = series.std(ddof=0)
        raw_value = series[mask].iloc[0]

        if pd.isna(std) or math.isclose(float(std), 0.0):
            z_value = 0.0
        else:
            z_value = float((raw_value - mean) / std)

        rank_series = series.rank(method="min", ascending=False)
        rank = int(rank_series[mask].iloc[0])

        sign = "＋" if loading >= 0 else "－"
        entries.append({
            "variable": col,
            "label": f"{col}（{sign}）",
            "loading": float(loading),
            "std_value": z_value,
            "rank": rank,
            "n_total": n_total,
        })

    entries.sort(key=lambda e: e["loading"], reverse=True)

    return {
        "pc_name": f"PC{pc_index + 1}",
        "region": region,
        "entries": entries,
    }

