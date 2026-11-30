import math

import pandas as pd

# REGION_COLUMN_CANDIDATES は既存の参照互換のため再エクスポートしている
from app.services.analysis.region_column import (  # noqa: F401
    REGION_COLUMN_CANDIDATES,
    find_region_column as _find_region_column_impl,
)

TARGET_RATE_COLUMNS = {
    "人口増減率",
    "社会増減率",
    "自然増減率",
    "転入率",
    "転出率",
    "出生率",
    "死亡率",
}

# 表示順（率のみを固定順で並べる）
TARGET_RATE_COLUMN_ORDER = [
    "人口増減率",
    "社会増減率",
    "自然増減率",
    "転入率",
    "転出率",
    "出生率",
    "死亡率",
]

def _find_region_column(df: pd.DataFrame) -> str:
    # 見出しが空欄（Unnamed: 0）でも検出できるよう region_column に委譲する
    return _find_region_column_impl(df, required=True)


def _to_number_if_possible(series: pd.Series) -> pd.Series:
    if pd.api.types.is_numeric_dtype(series):
        return series

    cleaned = (
        series.astype(str)
        .str.replace(",", "", regex=False)
        .str.replace("% ", "", regex=False)
        .str.replace("%", "", regex=False)
        .str.strip()
    )

    return pd.to_numeric(cleaned, errors="coerce")


def count_named_regions(df: pd.DataFrame, region_col: str) -> int:
    # 地域名は重複しないことがデータの前提なので、重複を除く処理（nunique など）はしない。
    # 平均・順位も重複を除かずに全行から計算しており、行の数で数えれば順位の分母と食い違わない。
    return int(df[region_col].notna().sum())


def build_overview_dataset(df: pd.DataFrame) -> dict:
    region_col = _find_region_column(df)

    working_df = add_target_rate_columns(df)
    for col in working_df.columns:
        if col == region_col:
            continue
        working_df[col] = _to_number_if_possible(working_df[col])

    # 率列のみを指定順で返す
    numeric_columns = [
        col
        for col in TARGET_RATE_COLUMN_ORDER
        if col in working_df.columns and pd.api.types.is_numeric_dtype(working_df[col])
    ]

    regions = (
        working_df[region_col]
        .dropna()
        .astype(str)
        .drop_duplicates()
        .sort_values()
        .tolist()
    )

    return {
        "region_column": region_col,
        "regions": regions,
        "metrics": numeric_columns,
    }


def build_region_overview(
    df: pd.DataFrame,
    selected_region: str,
    compare_region: str | None = None,
) -> dict:
    region_col = _find_region_column(df)
    region_count = count_named_regions(df, region_col)

    working_df = add_target_rate_columns(df)
    for col in working_df.columns:
        if col == region_col:
            continue
        working_df[col] = _to_number_if_possible(working_df[col])

    # 率列のみを固定順で返す
    numeric_columns = [
        col
        for col in TARGET_RATE_COLUMN_ORDER
        if col in working_df.columns and pd.api.types.is_numeric_dtype(working_df[col])
    ]

    working_df[region_col] = working_df[region_col].astype(str)

    selected_row = working_df.loc[working_df[region_col] == selected_region]
    if selected_row.empty:
        raise ValueError(f"選択された地域 '{selected_region}' が見つかりませんでした。")
    selected_row = selected_row.iloc[0]

    compare_row = None
    if compare_region:
        compare_row = working_df.loc[working_df[region_col] == compare_region]
        if compare_row.empty:
            raise ValueError(f"比較対象の地域 '{compare_region}' が見つかりませんでした。")
        compare_row = compare_row.iloc[0]

    metrics = []
    for metric in numeric_columns:
        series = working_df[metric].dropna()
        if series.empty:
            continue

        selected_value = selected_row[metric]
        mean_value = series.mean()

        rank_series = series.rank(method="min", ascending=False)
        selected_rank = None
        if selected_row.name in rank_series.index and not pd.isna(selected_value):
            selected_rank = int(rank_series.loc[selected_row.name])

        compare_value = None
        diff_vs_compare = None
        if compare_row is not None:
            compare_value = compare_row[metric]
            if pd.notna(selected_value) and pd.notna(compare_value):
                diff_vs_compare = float(selected_value - compare_value)

        deviation_score = None
        compare_deviation_score = None
        std = series.std(ddof=0)
        if pd.notna(std) and not math.isclose(float(std), 0.0):
            if pd.notna(selected_value):
                deviation_score = float((selected_value - mean_value) / std * 10 + 50)
            if compare_row is not None and pd.notna(compare_row[metric]):
                compare_deviation_score = float((compare_row[metric] - mean_value) / std * 10 + 50)

        metrics.append(
            {
                "metric": metric,
                "selected_value": None if pd.isna(selected_value) else float(selected_value),
                "compare_value": None
                if compare_value is None or pd.isna(compare_value)
                else float(compare_value),
                "mean": float(mean_value),
                "diff_from_mean": None
                if pd.isna(selected_value)
                else float(selected_value - mean_value),
                "diff_vs_compare": diff_vs_compare,
                "rank": selected_rank,
                "deviation_score": deviation_score,
                "compare_deviation_score": compare_deviation_score,
                "valid_region_count": int(series.size),
            }
        )

    return {
        "region_column": region_col,
        "selected_region": selected_region,
        "compare_region": compare_region,
        "region_count": region_count,
        "metrics": metrics,
    }

def build_population_pyramid(sheet_df: pd.DataFrame, region: str) -> dict:
    region_col = _find_region_column(sheet_df)

    df = sheet_df.copy()
    df[region_col] = df[region_col].astype(str)

    region_data = df[df[region_col] == region].copy()
    if region_data.empty:
        raise ValueError(f"指定された地域 '{region}' が見つかりませんでした。")
    
    #性別列
    sex_col = "性別"
    if sex_col not in df.columns:
        raise ValueError("性別を特定する列が見つかりませんでした。")
    
    #年齢列
    age_col = "年齢層"
    if age_col not in df.columns:
        raise ValueError("年齢層を特定する列が見つかりませんでした。")
    
    #人口列
    pop_col = "人口"
    if pop_col not in df.columns:
        raise ValueError("人口を特定する列が見つかりませんでした。")
    
    region_data[pop_col] = _to_number_if_possible(region_data[pop_col])
    region_data[age_col] = _to_number_if_possible(region_data[age_col])

    male_data = region_data[region_data[sex_col].str.contains("男")]
    female_data = region_data[region_data[sex_col].str.contains("女")]

    #年齢層でマージ
    merged = pd.merge(
        male_data[[age_col, pop_col]].rename(columns={pop_col: "male"}),
        female_data[[age_col, pop_col]].rename(columns={pop_col: "female"}),
        on=age_col,
        how="outer"
    ).fillna(0)

    merged = merged.sort_values(age_col).reset_index(drop=True)

    data = []
    for _, row in merged.iterrows():
        data.append({
            "age_group": int(row[age_col]) if pd.notna(row[age_col]) else 0,
            "male": int(row["male"]) ,
            "female": -int(row["female"])
        })

    return {
        "region": region,
        "data": data
    }

def build_feature_list_from_sheet(
        sheet_df: pd.DataFrame,
        region: str,
        variable_type: str,
        allowed_columns: set[str] | None = None,
) -> list[dict]:
    
    #地域列を見つける
    region_col = _find_region_column(sheet_df)

    df = sheet_df.copy()

    #地域列以外は数値化
    for col in df.columns:
        if col == region_col:
            continue
        df[col] = _to_number_if_possible(df[col])
    
    # 地域列を文字列に揃える
    df[region_col] = df[region_col].astype(str)

    # 指定された地域の行を抽出
    region_row = df[df[region_col] == region]
    if region_row.empty:
        raise ValueError(f"指定された地域 '{region}' が見つかりませんでした。") 
    region_row = region_row.iloc[0]

    #　数値列を対象にする
    numeric_columns = [
        col
        for col in df.columns
        if col != region_col and pd.api.types.is_numeric_dtype(df[col])
    ]

    if allowed_columns is not None:
        numeric_columns = [col for col in numeric_columns if col in allowed_columns]

    features = []

    for col in numeric_columns:
        series = df[col].dropna()

        #空列はスキップ
        if series.empty:
            continue

        raw_value = region_row[col]
        mean_value = series.mean()
        std_value = series.std(ddof=0)

        #対象地域が数値でない場合はスキップ
        if pd.isna(raw_value):
            continue

        # 標準偏差が0の列はスキップ
        if pd.isna(std_value) or math.isclose(float(std_value), 0.0):
            continue    

        z_score = float((raw_value - mean_value) / std_value)

        features.append({
            "name": col,
            "z_score": z_score,
            "raw_value": float(raw_value),
            "mean": float(mean_value),
            "std": float(std_value),
            "variable_type": variable_type, # 目的変数 or 説明変数
            "valid_region_count": int(series.size),
        })
    return features



def build_cause_features(
        target_sheet_df: pd.DataFrame,
        explanatory_sheet_df: pd.DataFrame,
        region: str,
) -> dict:
    
    target_sheet_df = add_target_rate_columns(target_sheet_df)

    # 目的変数は率列のみに限定（人口・前年度人口などは除外）
    target_features = build_feature_list_from_sheet(
        sheet_df=target_sheet_df,
        region=region,
        variable_type="target",
        allowed_columns=TARGET_RATE_COLUMNS,
    )

    # 想定される原因から説明変数候補の特徴量を作成
    explanatory_features = build_feature_list_from_sheet(
        sheet_df=explanatory_sheet_df,
        region=region,
        variable_type="explanatory",
    )

    # 目的変数・説明変数のグループ内それぞれで |z| 降順にソート
    target_features.sort(key=lambda x: abs(x["z_score"]), reverse=True)
    explanatory_features.sort(key=lambda x: abs(x["z_score"]), reverse=True)

    # 目的変数を上に、説明変数をその下に並べる
    features = target_features + explanatory_features

    return {
        "region": region,
        "target_region_count": count_named_regions(target_sheet_df, _find_region_column(target_sheet_df)),
        "explanatory_region_count": count_named_regions(
            explanatory_sheet_df, _find_region_column(explanatory_sheet_df)
        ),
        "features": features,
    }

def add_target_rate_columns(df: pd.DataFrame) -> pd.DataFrame:

    working_df = df.copy()

    #分母
    population_col = "人口"

    # 人口列が無ければ率計算をスキップしてそのまま返す
    if population_col not in working_df.columns:
        return working_df
    
    #先に人口列を数値化しておく
    working_df[population_col] = _to_number_if_possible(working_df[population_col])

    # 0除算を避けるため、人口が0の行はスキップする
    population_base = working_df[population_col].replace(0, pd.NA)

    # ここで率列の追加
    if "転入数" in working_df.columns:
        working_df["転入率"] = _to_number_if_possible(working_df["転入数"]) / population_base

    if "転出数" in working_df.columns:
        working_df["転出率"] = _to_number_if_possible(working_df["転出数"]) / population_base

    if "出生数" in working_df.columns:
        working_df["出生率"] = _to_number_if_possible(working_df["出生数"]) / population_base

    if "死亡数" in working_df.columns:
        working_df["死亡率"] = _to_number_if_possible(working_df["死亡数"]) / population_base
    
    if "自然増減数" in working_df.columns:
        working_df["自然増減率"] = _to_number_if_possible(working_df["自然増減数"]) / population_base
    
    if "社会増減数" in working_df.columns:
        working_df["社会増減率"] = _to_number_if_possible(working_df["社会増減数"]) / population_base
    
    if "人口増減数" in working_df.columns:
        working_df["人口増減率"] = _to_number_if_possible(working_df["人口増減数"]) / population_base

    return working_df

def _safe_float(value) -> float | None:
    if value is None or (isinstance(value, float) and pd.isna(value)):
        return None
    return float(value)


def build_feature_ranking(feature: str, region: str) -> dict:
    """指定した指標（feature）について、全市町村を値の降順でランキングする。

    feature は目的変数（率）または説明変数のいずれかの列名。
    rank 1 = 値が最も大きい（build_region_overview と同じ ascending=False）。
    """
    from app.services.data_processor import get_stored_dataframe, get_stored_sheets

    return build_feature_ranking_from_sheets(
        feature,
        region,
        target_sheet=get_stored_sheets("人口関係データ"),
        explanatory_sheet=get_stored_sheets("想定される原因"),
        main_dataframe=get_stored_dataframe(),
    )


def build_feature_ranking_from_sheets(
    feature: str,
    region: str,
    *,
    target_sheet: pd.DataFrame | None,
    explanatory_sheet: pd.DataFrame | None,
    main_dataframe: pd.DataFrame | None = None,
) -> dict:
    """build_feature_ranking と同じ計算を、渡されたシートに対して行う。"""
    # 指標がどのシート（列）に属するかを探す
    source_df: pd.DataFrame | None = None

    if target_sheet is not None:
        rated = add_target_rate_columns(target_sheet)
        if feature in rated.columns:
            source_df = rated

    if source_df is None:
        if explanatory_sheet is not None and feature in explanatory_sheet.columns:
            source_df = explanatory_sheet

    if source_df is None:
        if main_dataframe is not None:
            rated_main = add_target_rate_columns(main_dataframe)
            if feature in rated_main.columns:
                source_df = rated_main

    if source_df is None:
        raise ValueError(f"指標 '{feature}' が見つかりませんでした。")

    region_col = _find_region_column(source_df)

    work = source_df[[region_col, feature]].copy()
    work[region_col] = work[region_col].astype(str)
    work[feature] = _to_number_if_possible(work[feature])
    work = work.dropna(subset=[feature]).drop_duplicates(subset=[region_col])

    if work.empty:
        raise ValueError(f"指標 '{feature}' の有効な数値がありませんでした。")

    series = work.set_index(region_col)[feature]
    rank_series = series.rank(method="min", ascending=False)
    mean_value = float(series.mean())

    items = [
        {"rank": int(rank_series.loc[reg]), "region": reg, "value": float(val)}
        for reg, val in series.items()
    ]
    items.sort(key=lambda x: x["rank"])

    selected_ranking = None
    selected_value = None
    if region in series.index:
        selected_value = float(series.loc[region])
        selected_ranking = int(rank_series.loc[region])

    return {
        "feature": feature,
        "unit": None,
        "mean": mean_value,
        "selected_region": region,
        "selected_ranking": selected_ranking,
        "selected_value": selected_value,
        "items": items,
    }


def build_migration_overview(sheet_df: pd.DataFrame, region: str | None = None) -> dict:
    
    #県外転出状況から全市町村の転出データ・算出指標を返す
    region_col = _find_region_column(sheet_df)

    df = sheet_df.copy()
    df[region_col] = df[region_col].astype(str)

    #数値列に変換
    for col in df.columns:
        if col == region_col:
            continue
        df[col] = _to_number_if_possible(df[col])

    pop_col = "人口"
    if pop_col not in df.columns:
        raise ValueError("人口を特定する列が見つかりませんでした。")
    
    total_col = "全年代男女転出数"
    young_male_col = "15～39才男性転出数" if "15～39才男性転出数" in df.columns else "15~39才男性転出数"
    young_female_col = "15～39才女性転出数" if "15～39才女性転出数" in df.columns else "15~39才女性転出数"
    young_total_col = "15～39才男女転出数" if "15～39才男女転出数" in df.columns else "15~39才男女転出数"

    #対人口割合を算出
    population_base = df[pop_col].replace(0, pd.NA)

    df["全年代転出率"] = df[total_col] / population_base
    df["15~39才男性転出率"] = df[young_male_col] / population_base
    df["15~39才女性転出率"] = df[young_female_col] / population_base
    df["15~39才転出率"] = df[young_total_col] / population_base

    # --- 男女比率を算出 ---
    young_total = df[young_total_col].replace(0, pd.NA)
    df["男性比率"] = df[young_male_col] / young_total
    df["女性比率"] = df[young_female_col] / young_total

    regions = df[region_col].dropna().drop_duplicates().tolist()

    #全市町村のデータを配列で返す
    records = []
    for _, row in df.iterrows():
        name = row[region_col]
        records.append({
            "region": name,
            "population": _safe_float(row.get(pop_col)),
            "total_migration": _safe_float(row.get(total_col)),
            "young_male_migration": _safe_float(row.get(young_male_col)),
            "young_female_migration": _safe_float(row.get(young_female_col)),
            "young_total_migration": _safe_float(row.get(young_total_col)),
            "total_migration_rate": _safe_float(row.get("全年代転出率")),
            "young_migration_rate": _safe_float(row.get("15~39才転出率")),
            "young_male_migration_rate": _safe_float(row.get("15~39才男性転出率")),
            "young_female_migration_rate": _safe_float(row.get("15~39才女性転出率")),
            "male_ratio": _safe_float(row.get("男性比率")),
            "female_ratio": _safe_float(row.get("女性比率")),
        })

    #選択された市町村用のハイライトデータ

    selected = None
    if region:
        selected_row = df[df[region_col] == region]
        if selected_row.empty:
            raise ValueError(f"指定された地域 '{region}' が見つかりませんでした。")
        row = selected_row.iloc[0]

        #　全年代転出率の順位
        total_rank = int(df["全年代転出率"].rank(method="min", ascending=False).loc[selected_row.index[0]])
        young_rank = int(df["15~39才転出率"].rank(method="min", ascending=False).loc[selected_row.index[0]])

        selected = {
            "region": region,
            "population": _safe_float(row.get(pop_col)),
            "total_migration_rate": _safe_float(row.get("全年代転出率")),
            "young_migration_rate": _safe_float(row.get("15~39才転出率")),
            "male_ratio": _safe_float(row.get("男性比率")),
            "female_ratio": _safe_float(row.get("女性比率")),
            "total_rank": total_rank,
            "young_rank": young_rank,
            "total_count": len(regions),
        }



    return {
        "region_column": region_col,
        "regions": regions,
        "records": records,       
        "selected": selected
    }
