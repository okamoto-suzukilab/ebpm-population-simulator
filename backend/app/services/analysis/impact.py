from __future__ import annotations

import numpy as np
import pandas as pd
import statsmodels.api as sm

from app.services.analysis.overview import add_target_rate_columns
from app.services.analysis.region_column import align_region_column
from app.services.data_processor import get_stored_pca_components_count, get_stored_pca_labels

BASE_TARGET_COLUMNS = ["転入率", "転出率", "出生率", "死亡率"]
DEFAULT_N_COMPONENTS = 5

TARGET_SHEET_NAME = "人口関係データ"

# 派生目的変数（率）を base 目的変数の符号付き合成で定義
DERIVED_COMPOSITES: dict[str, tuple[list[str], list[int]]] = {
    "社会増減率": (["転入率", "転出率"], [1, -1]),
    "自然増減率": (["出生率", "死亡率"], [1, -1]),
    "人口増減率": (["転入率", "転出率", "出生率", "死亡率"], [1, -1, 1, -1]),
}

AGE_BINS = [
    ("0-14歳",   0,  14),
    ("15-24歳", 15,  24),
    ("25-34歳", 25,  34),
    ("35-44歳", 35,  44),
    ("45-54歳", 45,  54),
    ("55-64歳", 55,  64),
    ("65歳以上", 65, 999),
]

def to_numeric_if_possible(series: pd.Series) -> pd.Series:
    if pd.api.types.is_numeric_dtype(series):
        return series

    cleaned = (
        series.astype(str)
        .str.replace(",", "", regex=False)
        .str.replace("%", "", regex=False)
        .str.strip()
    )
    return pd.to_numeric(cleaned, errors="coerce")


def prepare_target_dataframe(df: pd.DataFrame, region_col: str) -> pd.DataFrame:
    # 転入率/転出率/出生率/死亡率 は生データに存在しないため、
    # 人口・転入数等から動的に計算した派生列を付加する。
    working_df = add_target_rate_columns(df)
    for col in working_df.columns:
        if col == region_col:
            continue
        working_df[col] = to_numeric_if_possible(working_df[col])

    for col in BASE_TARGET_COLUMNS:
        if col in working_df.columns:
            working_df[col] = working_df[col] * 100 
    return working_df


def build_impact_options(pca_result: dict | None, df: pd.DataFrame) -> dict:
    if pca_result is None:
        return {"pca_executed": False}

    region_col = pca_result.get("region_column")
    enriched_df = add_target_rate_columns(df)
    available_targets = [col for col in BASE_TARGET_COLUMNS if col in enriched_df.columns]

    # PCA 全成分数 (= 上限) と、PCA ページでユーザーが選択・保存した値を分けて返す。
    # 保存値が無いか不正な場合は 5（または上限）にフォールバックする。
    max_components = len(pca_result.get("explained_variance_ratio", []))
    stored = get_stored_pca_components_count()
    if isinstance(stored, int) and 1 <= stored <= max_components:
        n_components = stored
    else:
        n_components = min(DEFAULT_N_COMPONENTS, max_components)

    return {
        "pca_executed": True,
        "n_components": n_components,
        "max_components": max_components,
        "available_targets": available_targets,
        "region_column": region_col,
        "pc_labels": get_stored_pca_labels(),
    }


def _ols_fit(y: np.ndarray, x_scores: np.ndarray):
    x_with_const = sm.add_constant(x_scores, has_constant="add")
    return sm.OLS(y, x_with_const).fit()


def _adj_r_squared(actual: np.ndarray, fitted: np.ndarray, n_predictors: int) -> float:
    n = len(actual)
    if n - n_predictors - 1 <= 0:
        return float("nan")
    ss_res = float(np.sum((actual - fitted) ** 2))
    ss_tot = float(np.sum((actual - actual.mean()) ** 2))
    if ss_tot <= 0:
        return float("nan")
    r2 = 1.0 - ss_res / ss_tot
    return float(1.0 - (1.0 - r2) * (n - 1) / (n - n_predictors - 1))


def build_population_structure(pyramid_df: pd.DataFrame, region_col: str) -> pd.DataFrame:
    df = pyramid_df.copy()
    age_col = "年齢層"
    pop_col = "人口"

    df[age_col] = pd.to_numeric(df[age_col], errors="coerce")
    df[pop_col] = pd.to_numeric(df[pop_col], errors="coerce")
    df = df.dropna(subset=[region_col, age_col, pop_col])

    grouped = df.groupby([region_col, age_col])[pop_col].sum()
    
    records = []
    for region, region_df in grouped.groupby(level=0):
        total_pop = region_df.sum()
        if total_pop == 0:
            continue
        row: dict = {region_col: str(region)}
        for label, lo, hi in AGE_BINS:
            age_mask = (region_df.index.get_level_values(age_col) >= lo) & \
                (region_df.index.get_level_values(age_col) <= hi)
            row[label] = float(region_df[age_mask].sum() / total_pop)

        records.append(row)

    return pd.DataFrame(records).set_index(region_col)



def run_impact_from_pca(
    pca_result: dict,
    df: pd.DataFrame,
    n_components: int,
    pyramid_df: pd.DataFrame | None = None,
) -> dict:
    scores_all = np.array(pca_result["scores"], dtype=float)
    components_all = np.array(pca_result["components"], dtype=float)
    feature_columns = list(pca_result["columns"])
    pca_regions = [str(r) for r in pca_result["regions"]]
    region_col = pca_result.get("region_column")

    if region_col is None:
        raise ValueError("PCA結果の地域列が見つかりません。")

    # 目的変数シートの見出しが空欄／別名でも、PCA 側の地域列名に揃えて扱う
    try:
        df = align_region_column(df, region_col)
    except ValueError as exc:
        raise ValueError(
            f"「{TARGET_SHEET_NAME}」シートに地域（市町村名）の列が見つかりません。"
        ) from exc

    # 人口ピラミッドシートの地域列も同様に揃える。見つからない場合は
    # 2 段階目（人口構造による残差回帰）だけをスキップする。
    aligned_pyramid_df: pd.DataFrame | None = None
    if pyramid_df is not None:
        try:
            aligned_pyramid_df = align_region_column(pyramid_df, region_col)
        except ValueError:
            aligned_pyramid_df = None

    n_components = max(1, min(int(n_components), scores_all.shape[1]))
    scores = scores_all[:, :n_components]
    components = components_all[:n_components, :]

    working_df = prepare_target_dataframe(df, region_col)
    target_df = (
        working_df.assign(**{region_col: working_df[region_col].astype(str)})
        .drop_duplicates(subset=region_col, keep="first")
        .set_index(region_col)
        .reindex(pca_regions)
    )

    available_targets = [col for col in BASE_TARGET_COLUMNS if col in target_df.columns]
    if not available_targets:
        raise ValueError("目的変数が見つかりません。")

    pc_names = [f"PC{i + 1}" for i in range(n_components)]

    targets_results: dict[str, dict] = {}
    fitted_full: dict[str, pd.Series] = {}
    actual_full: dict[str, pd.Series] = {}

    for target_col in available_targets:
        y_series = target_df[target_col].dropna()
        if len(y_series) <= n_components + 1:
            continue

        valid_mask = np.array([r in y_series.index for r in pca_regions])
        x = scores[valid_mask]
        y = y_series.values.astype(float)

        model = _ols_fit(y=y, x_scores=x)

        stage1_fitted = np.array(model.fittedvalues, dtype=float)
        residuals = y - stage1_fitted

        stage2_fitted = np.zeros_like(residuals)
        stage2_info: dict | None = None

        if aligned_pyramid_df is not None:
            pop_struct = build_population_structure(aligned_pyramid_df, region_col)

            valid_regions = [r for r, flag in zip(pca_regions, valid_mask) if flag]
            common_regions = [r for r in valid_regions if r in pop_struct.index]

            if len(common_regions) > len(AGE_BINS) + 1:
                idx_in_valid = [valid_regions.index(r) for r in common_regions]
                x2 = pop_struct.loc[common_regions].values
                x2_with_const = sm.add_constant(x2, has_constant="add")
                stage2_model = sm.OLS(residuals[idx_in_valid], x2_with_const).fit()

                for pos, idx in enumerate(idx_in_valid):
                    stage2_fitted[idx] = stage2_model.fittedvalues[pos]

                age_labels = [label for label, _, _ in AGE_BINS]
                stage2_info = {
                    "variables": age_labels,
                    "coefficients": dict(zip(age_labels, stage2_model.params[1:])),
                    "p_values": dict(zip(age_labels, stage2_model.pvalues[1:])),
                }
        
        combined_fitted = stage1_fitted + stage2_fitted

        n_pred_combined = n_components + (len(AGE_BINS) if stage2_info is not None else 0)

        pc_coefs = [float(v) for v in model.params[1:]]
        pc_se = [float(v) for v in model.bse[1:]]
        pc_p = [float(v) for v in model.pvalues[1:]]

        beta_pc = np.array(pc_coefs)
        contribution_values = beta_pc @ components

        targets_results[target_col] = {
            "adj_r_squared": _adj_r_squared(y, combined_fitted, n_pred_combined),
            "coefficients": dict(zip(pc_names, pc_coefs)),
            "std_err": dict(zip(pc_names, pc_se)),
            "p_values": dict(zip(pc_names, pc_p)),
            "contributions": {
                "labels": feature_columns,
                "values": [float(v) for v in contribution_values],
            },
            "stage2_info": stage2_info,
        }

        fitted_full[target_col] = pd.Series(combined_fitted, index=y_series.index)
        actual_full[target_col] = pd.Series(y, index=y_series.index)

    derived_composites = [
        ("社会増減率", ["転入率", "転出率"], [1, -1]),
        ("自然増減率", ["出生率", "死亡率"], [1, -1]),
        ("人口増減率", ["転入率", "転出率", "出生率", "死亡率"], [1, -1, 1, -1]),
    ]
    derived_contributions: dict[str, dict] = {}
    for label, keys, signs in derived_composites:
        if all(k in targets_results for k in keys):
            combined_contrib = np.zeros(len(feature_columns))
            for k, sign in zip(keys, signs):
                combined_contrib += sign * np.array(targets_results[k]["contributions"]["values"])
            derived_contributions[label] = {
                "labels": feature_columns,
                "values": [float(v) for v in combined_contrib],
            }

    return {
        "n_components": n_components,
        "feature_columns": feature_columns,
        "pc_labels": get_stored_pca_labels(),
        "targets": targets_results,
        "aggregate_metrics": _calculate_aggregate_metrics(
            fitted_full, actual_full, n_components
        ),
        "derived_contributions": derived_contributions,
        "fit_data": build_fit_data(fitted_full, actual_full),
    }


def compute_pc_scatter(pc: str, target: str) -> dict:
    """主成分スコア(x) × 目的変数の値(y) を地域ごとにプロットする散布図データ。

    Impact 画面の「主成分の偏回帰係数」グラフの棒クリックで使用する。
    """
    from app.services.analysis.scatter_correlation import _azimuth_colors
    from app.services.data_processor import get_stored_pca_result, get_stored_sheets

    pca_result = get_stored_pca_result()
    if pca_result is None:
        raise ValueError("PCAの結果が見つかりません。先にPCAを実行してください。")

    try:
        pc_idx = int(str(pc).replace("PC", "")) - 1
    except ValueError as exc:
        raise ValueError(f"主成分名が不正です: {pc}") from exc

    scores = np.array(pca_result["scores"], dtype=float)
    if pc_idx < 0 or pc_idx >= scores.shape[1]:
        raise ValueError("主成分のインデックスが範囲外です。")

    regions = [str(r) for r in pca_result["regions"]]
    region_col = pca_result.get("region_column")
    if region_col is None:
        raise ValueError("PCA結果の地域列が見つかりません。")

    df = get_stored_sheets(TARGET_SHEET_NAME)
    if df is None:
        raise ValueError(f"「{TARGET_SHEET_NAME}」シートが見つかりません。")

    try:
        df = align_region_column(df, region_col)
    except ValueError as exc:
        raise ValueError(
            f"「{TARGET_SHEET_NAME}」シートに地域（市町村名）の列が見つかりません。"
        ) from exc

    working = prepare_target_dataframe(df, region_col)
    working[region_col] = working[region_col].astype(str)
    tdf = working.drop_duplicates(subset=region_col, keep="first").set_index(region_col)

    if target in DERIVED_COMPOSITES:
        keys, signs = DERIVED_COMPOSITES[target]
        if not all(k in tdf.columns for k in keys):
            raise ValueError(f"目的変数「{target}」を計算できません。")
        target_series = sum(sign * tdf[k] for k, sign in zip(keys, signs))
    elif target in tdf.columns:
        target_series = tdf[target]
    else:
        raise ValueError(f"目的変数「{target}」が見つかりません。")

    xs: list[float] = []
    ys: list[float] = []
    regs: list[str] = []
    for i, r in enumerate(regions):
        if r not in target_series.index:
            continue
        y_val = target_series.loc[r]
        if pd.isna(y_val):
            continue
        xs.append(float(scores[i, pc_idx]))
        ys.append(float(y_val))
        regs.append(r)

    colors = _azimuth_colors(xs, ys)
    data = [
        {"x": x, "y": y, "region": rg, "color": c}
        for x, y, rg, c in zip(xs, ys, regs, colors)
    ]
    return {"col_x": pc, "col_y": target, "data": data}


def build_fit_data(
        fitted_full: dict[str, pd.Series],
        actual_full: dict[str, pd.Series],
) -> dict[str, list[dict]]:
    
    fit_data: dict[str, list[dict]] = {}

    for target_col in actual_full.keys():
        if target_col not in fitted_full:
            continue

        actual_series = actual_full[target_col]
        fitted_series = fitted_full[target_col]

        items: list[dict] = []

        for region in actual_series.index:
            a = actual_series.loc[region]
            p = fitted_series.loc[region]
            if pd.isna(a) or pd.isna(p):
                continue
            items.append({
                "region": str(region),
                "actual": float(a),
                "predicted": float(p),
            })
        if items:
            fit_data[target_col] = items

    composites = [
        ("社会増減率", ["転入率", "転出率"], [1, -1]),
        ("自然増減率", ["出生率", "死亡率"], [1, -1]),
        ("人口増減率", ["転入率", "転出率", "出生率", "死亡率"], [1, -1, 1, -1]),   
    ]
    for label, keys, signs in composites:
        if any(k not in fitted_full for k in keys):
            continue
        
        idx = fitted_full[keys[0]].index
        for k in keys[1:]:
            idx = idx.intersection(fitted_full[k].index)    
        if len(idx) == 0:
            continue

        items = []
        for region in idx:
            a_sum = sum(sign * actual_full[k].loc[region] for k, sign in zip(keys, signs))
            p_sum = sum(sign * fitted_full[k].loc[region] for k, sign in zip(keys, signs))
            items.append({
                "region": str(region),
                "actual": a_sum,
                "predicted": p_sum,
            })
        if items:
            fit_data[label] = items
    return fit_data


def _adj_r_squared_for_composite(
    fitted_full: dict[str, pd.Series],
    actual_full: dict[str, pd.Series],
    keys: list[str],
    signs: list[int],
    n_predictors: int,
) -> float | None:
    if any(k not in fitted_full for k in keys):
        return None

    idx = fitted_full[keys[0]].index
    for k in keys[1:]:
        idx = idx.intersection(fitted_full[k].index)

    if len(idx) <= n_predictors + 1:
        return None

    fitted_composite = np.zeros(len(idx))
    actual_composite = np.zeros(len(idx))
    for k, sign in zip(keys, signs):
        fitted_composite += sign * fitted_full[k].loc[idx].values
        actual_composite += sign * actual_full[k].loc[idx].values

    return _adj_r_squared(actual_composite, fitted_composite, n_predictors)


def _calculate_aggregate_metrics(
    fitted_full: dict[str, pd.Series],
    actual_full: dict[str, pd.Series],
    n_components: int,
) -> dict[str, float]:
    metrics: dict[str, float] = {}

    composites = [
        ("社会増減率", ["転入率", "転出率"], [1, -1]),
        ("自然増減率", ["出生率", "死亡率"], [1, -1]),
        ("人口増減率", ["転入率", "転出率", "出生率", "死亡率"], [1, -1, 1, -1]),
    ]

    for label, keys, signs in composites:
        value = _adj_r_squared_for_composite(
            fitted_full, actual_full, keys, signs, n_components
        )
        if value is not None:
            metrics[label] = value

    return metrics
