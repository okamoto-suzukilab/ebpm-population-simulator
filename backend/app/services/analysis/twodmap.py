from __future__ import annotations

import math
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans

from app.services.analysis.overview import _find_region_column, _to_number_if_possible

# クラスタ数の探索範囲の上限（実際の k は BIC で自動決定 / X-means 形式）
KMAX = 8

def _build_feature_matrix(
    explanatory_df: pd.DataFrame,
    feature_columns: list[str], 
) -> tuple[pd.DataFrame, str]:
    region_col = _find_region_column(explanatory_df)
    if region_col is None:
        raise ValueError("地域を特定する列が見つかりません。")
    df = explanatory_df.copy()
    df[region_col] = df[region_col].astype(str)

    for col in df.columns:
        if col == region_col:
            continue
        df[col] = _to_number_if_possible(df[col])
    
    available = [c for c in feature_columns if c in df.columns]
    if not available:
        raise ValueError("Impact の特徴量と説明変数シートの列が一致しません。")
    
    matrix = (
        df[[region_col] + available]
        .drop_duplicates(subset=region_col, keep="first")
        .set_index(region_col)
    )
    return matrix, region_col

def _bic_kmeans(arr: np.ndarray, labels: np.ndarray, centers: np.ndarray) -> float:
    """
    K-means の BIC を X-means 論文 (Pelleg & Moore, 2000) 形式で計算する。
    球状ガウス混合モデル仮定。次元数 d を対数尤度・分散推定に正しく反映する。
    値が大きいほど良いモデル。

    導出:
      σ̂² = RSS / ((R - K) * d)                            （次元あたり分散の不偏推定）
      ℓ̂ = Σ R_n log R_n - R log R
           - (R*d/2) log(2π σ̂²) - (R - K)*d / 2          （混合重み込みの対数尤度）
      p  = K * (d + 1)                                    （K-1 混合 + K*d 平均 + 1 分散 + 1）
      BIC = ℓ̂ - (p/2) * log(R)
    """
    R, d = arr.shape
    K = centers.shape[0]
    if d <= 0 or K < 1:
        return -np.inf

    sizes = np.array([int(np.sum(labels == i)) for i in range(K)])
    sizes = sizes[sizes > 0]
    K_eff = int(len(sizes))
    if K_eff < 1 or R - K_eff <= 0:
        return -np.inf

    rss = 0.0
    for i in range(K):
        members = arr[labels == i]
        if len(members) == 0:
            continue
        rss += float(np.sum((members - centers[i]) ** 2))

    sigma2 = rss / ((R - K_eff) * d)
    if sigma2 <= 0:
        return -np.inf

    log_likelihood = (
        float(np.sum(sizes * np.log(sizes)))
        - R * float(np.log(R))
        - (R * d / 2.0) * float(np.log(2 * np.pi * sigma2))
        - (R - K_eff) * d / 2.0
    )
    free_params = K_eff * (d + 1)
    return float(log_likelihood - 0.5 * free_params * np.log(R))


def _cluster_variables_by_correlation(
    matrix: pd.DataFrame,
    feature_columns: list[str],
    kmax: int = KMAX,
) -> dict[str, int]:
    """
    変数間の相関行列を特徴量として X-means クラスタリングする。
    各変数の「他変数との相関プロファイル」(相関行列のその変数の行) が
    似ている変数同士が同じクラスターになる。
    k は k=2..kmax の中で X-means 形式の BIC が最大のものを自動選択する。
    """
    cols = [c for c in feature_columns if c in matrix.columns]
    if len(cols) <= 2:
        return {col: i + 1 for i, col in enumerate(cols)}

    sub = matrix[cols].astype(float)
    corr = sub.corr().fillna(0.0)
    arr = corr.values  # shape: (R, R) = (n_variables, n_variables)
    n = arr.shape[0]
    k_upper = min(kmax, n - 1)

    best_bic = -np.inf
    best_labels: np.ndarray | None = None

    for k in range(2, k_upper + 1):
        km = KMeans(n_clusters=k, random_state=42, n_init=10)
        labels = km.fit_predict(arr)
        if len(set(labels)) < 2:
            continue
        bic = _bic_kmeans(arr, labels, km.cluster_centers_)
        if bic > best_bic:
            best_bic = bic
            best_labels = labels

    if best_labels is None:
        best_labels = np.zeros(n, dtype=int)

    return {col: int(label) + 1 for col, label in zip(cols, best_labels)}

def _deviation_score_for_region(
    matrix: pd.DataFrame,
    region: str,
) -> dict[str, float | None]:
    if region not in matrix.index:
        raise ValueError(f"地域 '{region}' が説明変数シートに見つかりません。")
    
    row = matrix.loc[region]
    result: dict[str, float | None] = {}
    for col in matrix.columns:
        series = matrix[col].dropna()
        if series.empty:
            result[col] = None
            continue
        mean = float(series.mean())
        std = float(series.std(ddof=0))
        raw = row[col]
        if pd.isna(raw) or math.isclose(std, 0.0):
            result[col] = None
            continue
        result[col] = (raw - mean) / std
    return result

def _quadrant(x: float | None, y: float | None) -> str | None:
    if x is None or y is None:
        return None
    if x >= 0 and y >= 0:
        return "強み×機会"
    if x < 0 and y >= 0:
        return "弱み×機会"
    if x < 0 and y < 0:
        return "弱み×脅威"
    return "強み×脅威"


def _dominant_pc_per_variable(
    pca_result: dict | None,
    feature_columns: list[str],
    n_components: int,
) -> dict[str, int]:
    """
    各説明変数について、PCAローディングの絶対値が最大となる主成分(1-based)を返す。
    PCA結果がない場合はすべて 0 を返す。
    """
    if pca_result is None:
        return {col: 0 for col in feature_columns}

    components = np.array(pca_result.get("components") or [], dtype=float)
    pca_columns = list(pca_result.get("columns") or [])
    if components.size == 0 or not pca_columns:
        return {col: 0 for col in feature_columns}

    k = max(1, min(int(n_components or components.shape[0]), components.shape[0]))
    components = components[:k, :]

    col_to_idx = {c: i for i, c in enumerate(pca_columns)}
    result: dict[str, int] = {}
    for col in feature_columns:
        if col not in col_to_idx:
            result[col] = 0
            continue
        loadings = components[:, col_to_idx[col]]
        result[col] = int(np.argmax(np.abs(loadings))) + 1
    return result

def build_twodmap_options(
    impact_result: dict | None,
    explanatory_df: pd.DataFrame | None,
) -> dict:
    if impact_result is None or explanatory_df is None:
        return {"available": False, "reason": "PCAの結果や説明変数シートが見つかりません。"}
    
    contributions = (impact_result.get("derived_contributions") or {}).get("人口増減率")
    if not contributions:
        return {"available": False}

    feature_columns = contributions["labels"]
    try:
        matrix, region_col = _build_feature_matrix(explanatory_df, feature_columns)
    except ValueError as e:
        return {"available": False}

    return {
        "available": True,
        "region_column": region_col,
        "regions": [str(r) for r in matrix.index],
    }

# 2Dマップの縦軸（寄与度）に使える目的変数（率）。いずれも derived_contributions に存在する。
TWODMAP_TARGETS = ["人口増減率", "社会増減率", "自然増減率"]


def build_twodmap_dataset(
    impact_result: dict,
    explanatory_df: pd.DataFrame,
    region: str,
    pca_result: dict | None = None,
    target: str = "人口増減率",
) -> dict:
    if target not in TWODMAP_TARGETS:
        raise ValueError(f"対象指標 '{target}' は使用できません。")

    contributions = (impact_result.get("derived_contributions") or {}).get(target)
    if not contributions:
        raise ValueError(f"Impactの結果から{target}の寄与が見つかりません。")

    feature_columns: list[str] = contributions["labels"]
    contrib_values: list[float] = contributions["values"]
    contrib_map = dict(zip(feature_columns, contrib_values))

    matrix, _ = _build_feature_matrix(explanatory_df, feature_columns)
    deviations = _deviation_score_for_region(matrix, region)

    points_xy = [
        (col, deviations.get(col), float(contrib_map.get(col, 0.0)))
        for col in feature_columns
    ]

    cluster = _cluster_variables_by_correlation(matrix, feature_columns)
    cluster_count = len({cid for cid in cluster.values() if cid > 0})

    n_components = int(impact_result.get("n_components") or 0)
    dominant_pc = _dominant_pc_per_variable(pca_result, feature_columns, n_components)
    pc_labels = impact_result.get("pc_labels") or {}

    points: list[dict] = []
    for name, x, y in points_xy:
        points.append({
            "name": name,
            "x": x,
            "y": y,
            "cluster": cluster.get(name, 0),
            "dominant_pc": dominant_pc.get(name, 0),
            "quadrant": _quadrant(x, y),
        })
    return {
        "region": region,
        "target": target,
        "cluster_count": cluster_count,
        "n_components": n_components,
        "pc_labels": pc_labels,
        "points": points,
    }

def build_variable_ranking(
        explanatory_df: pd.DataFrame,
        feature: str,
        region: str,
) -> dict:
    
    region_col = _find_region_column(explanatory_df)
    if feature not in explanatory_df.columns:
        raise ValueError(f"説明変数 '{feature}' が説明変数シートに見つかりません。")
    
    df = explanatory_df[[region_col, feature]].copy()
    df[region_col] = df[region_col].astype(str)
    df[feature] = _to_number_if_possible(df[feature])

    df = df.drop_duplicates(subset=region_col, keep="first")
    df = df.dropna(subset=[feature])

    if df.empty:
        return{
            "feature": feature,
            "unit": None,
            "mean": None,
            "selected_region": None,
            "selected_ranking": None,
            "selected_value": None,
            "items": [],
        }

    df = df.sort_values(feature, ascending=False).reset_index(drop=True)
    df["ranking"] = df.index + 1

    mean_value = float(df[feature].mean())

    selected_row = df[df[region_col] == str(region)]
    if selected_row.empty:
        selected_ranking = None
        selected_value = None
    else:
        selected_ranking = int(selected_row["ranking"].iloc[0])
        selected_value = float(selected_row[feature].iloc[0])

    items = [
        {
            "rank": int(row["ranking"]),
            "region": str(row[region_col]),
            "value": float(row[feature]),
        }
        for _, row in df.iterrows()
    ]

    return {
        "feature": feature,
        "unit": None,
        "mean": mean_value,
        "selected_region": str(region),
        "selected_ranking": selected_ranking,
        "selected_value": selected_value,
        "items": items,
    }
