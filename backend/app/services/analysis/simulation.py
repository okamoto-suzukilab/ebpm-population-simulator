import numpy as np
import pandas as pd
from app.services.analysis.pca import to_number_if_possible

DERIVED_COMPOSITES = {
    "社会増減率": (["転入率", "転出率"], [1, -1]),
    "自然増減率": (["出生率", "死亡率"], [1, -1]),
    "人口増減率": (["転入率", "転出率", "出生率", "死亡率"], [1, -1, 1, -1]),
}

TARGET_LABELS = ["社会増減率", "自然増減率", "人口増減率"]


def _get_pc_coefficients(impact_result: dict, target: str) -> dict[str, float]:

    targets = impact_result.get("targets", {})

    if target in targets:
        return dict(targets[target]["coefficients"])

    if target in DERIVED_COMPOSITES:
        keys, signs = DERIVED_COMPOSITES[target]
        if not all(k in targets for k in keys):
            raise ValueError(f"One or more components for derived composite '{target}' are missing in impact result targets.")
        combined: dict[str, float] = {}
        for k, sign in zip(keys, signs):
            for pc, beta in targets[k]["coefficients"].items():
                combined[pc] = combined.get(pc, 0.0) + sign * beta
        return combined

    raise ValueError(f"Target '{target}' not found in impact result targets.")


def _get_contributions(impact_result: dict, target: str) -> dict[str, float]:

    derived = impact_result.get("derived_contributions", {})
    targets = impact_result.get("targets", {})

    if target in derived:
        block = derived[target]
    elif target in targets:
        block = targets[target]["contributions"]
    else:
        raise ValueError(f"Target '{target}' not found in impact result.")

    return dict(zip(block["labels"], block["values"]))


def _baseline_value(impact_result: dict, target: str, region: str) -> dict:

    fit_data = impact_result.get("fit_data", {})
    items = fit_data.get(target)
    if not items:
        raise ValueError(f"Target '{target}' not found in fit data.")

    for item in items:
        if str(item["region"]) == str(region):
            return {"predicted": float(item["predicted"]), "actual": float(item["actual"])}

    raise ValueError(f"Region '{region}' not found for target '{target}' in fit data.")


def _current_value(cause_df: pd.DataFrame, region_col: str, region: str, var: str) -> float:
    if var not in cause_df.columns:
        raise ValueError(f"Variable '{var}' not found in cause dataframe.")
    sub = cause_df.loc[cause_df[region_col].astype(str) == str(region), var]
    if sub.empty:
        raise ValueError(f"Value for variable '{var}' is missing for region '{region}'.")
    val = to_number_if_possible(sub).iloc[0]
    if pd.isna(val):
        raise ValueError(f"Value for variable '{var}' in region '{region}' is not a valid number.")

    return float(val)


def run_simulation(pca_result: dict, impact_result: dict, cause_df: pd.DataFrame, request) -> dict:
    region = request.region
    target = request.target

    contributions = _get_contributions(impact_result, target)
    columns = pca_result["columns"]
    scales = dict(zip(columns, pca_result["standardized_scales"]))
    means = dict(zip(columns, pca_result["standardized_means"]))
    region_col = pca_result["region_column"]

    # --- 変数モード ---
    variable_effects = []
    for ch in request.variable_changes:
        var = ch.name
        if var not in contributions:
            raise ValueError(f"Variable '{var}' not found in contributions for target '{target}'.")

        scale = scales.get(var)
        if scale is None or scale == 0:
            raise ValueError(f"Scale for variable '{var}' is missing or zero, cannot standardize change.")

        c_j = contributions[var]
        x_before = _current_value(cause_df, region_col, region, var)

        if ch.mode == "percent":
            x_after = x_before * (1 + ch.value / 100)
        elif ch.mode == "absolute":
            x_after = x_before + ch.value
        else:
            raise ValueError(f"Unknown change mode '{ch.mode}' for variable '{var}'.")

        delta_z = (x_after - x_before) / scale
        target_delta = c_j * delta_z

        variable_effects.append({
            "name": var,
            "mode": ch.mode,
            "change_rate": ch.value if ch.mode == "percent" else None,
            "value_before": x_before,
            "value_after": x_after,
            "value_delta": x_after - x_before,
            "unit": None,
            "contribution": c_j,
            "standardized_delta": delta_z,
            "target_delta": target_delta,
            "region_mean": means.get(var),
        })

    # --- 主成分モード ---
    pc_coeffs = _get_pc_coefficients(impact_result, target) if request.pc_changes else {}
    scores = np.asarray(pca_result["scores"], dtype=float)
    pc_labels = impact_result.get("pc_labels", {}) or {}

    pc_effects = []
    for ch in request.pc_changes:
        pc = ch.pc
        if pc not in pc_coeffs:
            raise ValueError(f"Principal component '{pc}' not found in coefficients for target '{target}'.")
        k = int(pc[2:]) - 1
        if k < 0 or k >= scores.shape[1]:
            raise ValueError(f"Principal component index out of range: '{pc}'.")

        std_k = float(scores[:, k].std(ddof=0))
        if std_k == 0:
            raise ValueError(f"Standard deviation of scores for principal component '{pc}' is zero, cannot standardize change.")

        beta_k = pc_coeffs[pc]
        if ch.mode == "deviation":
            # 偏差値 +10 = +1σ（50±10 スケール）
            delta_score = ch.value * std_k / 10.0
        elif ch.mode == "percent":
            # 標準偏差に対する割合。+100% = +1σ（偏差値+10 と整合）
            delta_score = (ch.value / 100.0) * std_k
        else:
            raise ValueError(f"Unknown change mode '{ch.mode}' for principal component '{pc}'.")
        target_delta = beta_k * delta_score

        pc_effects.append({
            "pc": pc,
            "label": pc_labels.get(pc),
            "mode": ch.mode,
            "value": ch.value,
            "delta_score": delta_score,
            "coefficient": beta_k,
            "target_delta": target_delta,
        })

    # --- 合算 ---
    total_delta = (
        sum(e["target_delta"] for e in variable_effects)
        + sum(e["target_delta"] for e in pc_effects)
    )

    for e in (*variable_effects, *pc_effects):
        e["share_of_total"] = (e["target_delta"] / total_delta) if total_delta else None

    baseline = _baseline_value(impact_result, target, region)
    after = baseline["predicted"] + total_delta

    return {
        "region": region,
        "target": target,
        "baseline": baseline,
        "after": after,
        "delta": total_delta,
        "unit": "%ポイント",
        "variable_effects": variable_effects,
        "pc_effects": pc_effects,
        "warnings": [],
    }


def _build_current_values(cause_df, region_col, regions, var_names) -> dict:

    df = cause_df.drop_duplicates(subset=region_col, keep="first").copy()
    df[region_col] = df[region_col].astype(str)
    df = df.set_index(region_col)

    numeric = {var: to_number_if_possible(df[var]) for var in var_names if var in df.columns}

    result = {}
    for region in regions:
        row = {}
        for var, series in numeric.items():
            if region in series.index and pd.notna(series.loc[region]):
                row[var] = float(series.loc[region])
        result[region] = row
    return result


def build_decomposition(impact_result: dict) -> dict:
    """各指標の要因分解（積み上げ棒グラフ用）を返す。

    複合指標（例: 自然増減率 = 出生率 − 死亡率）はサブ指標ごとに符号付き寄与を
    系列として持たせ、フロントで積み上げて表示する。単一指標は1系列。
    返り値: { 指標名: {"labels": [変数...], "series": [{"name", "values"}...]} }
    """
    targets_block = impact_result.get("targets", {}) or {}
    result: dict = {}

    # 単一指標（出生率・死亡率 など）— 1系列
    for t, info in targets_block.items():
        contributions = info.get("contributions") or {}
        labels = list(contributions.get("labels", []))
        values = [float(v) for v in contributions.get("values", [])]
        if not labels:
            continue
        result[t] = {"labels": labels, "series": [{"name": t, "values": values}]}

    # 複合指標 — サブ指標ごとに符号付き寄与を積み上げ
    for comp, (keys, signs) in DERIVED_COMPOSITES.items():
        if not all(k in targets_block for k in keys):
            continue
        base_labels = list(targets_block[keys[0]]["contributions"]["labels"])
        series = []
        for k, sign in zip(keys, signs):
            cmap = dict(zip(
                targets_block[k]["contributions"]["labels"],
                targets_block[k]["contributions"]["values"],
            ))
            values = [float(sign) * float(cmap.get(lbl, 0.0)) for lbl in base_labels]
            series.append({"name": k, "values": values})
        result[comp] = {"labels": base_labels, "series": series}

    return result


def build_decomposition_by_region(
    base_decomp: dict,
    current_values: dict,
    means: dict,
    scales: dict,
    regions: list,
) -> dict:
    """build_decomposition の寄与度（傾き c_j）を市町村ごとの寄与に変換する。

    各変数の寄与は c_j × z_j(r)（z_j(r) = (x_j(r) − mean_j) / scale_j）。
    これを全変数で足すと「その市町村の予測値 − 県平均」になり、
    "この市町村が県平均からどの変数でズレているか" を表す地域別の要因分解になる。
    値が取れない（scale=0 や欠損）変数は寄与 0 として扱う。
    返り値: { 地域名: { 指標名: {"labels", "series"} } }
    """
    result: dict = {}
    for region in regions:
        raw = current_values.get(region, {})
        # 変数ごとの標準化値 z_j(r)
        z: dict[str, float] = {}
        for var, val in raw.items():
            scale = scales.get(var)
            if scale:
                z[var] = (float(val) - float(means.get(var, 0.0))) / float(scale)

        region_decomp: dict = {}
        for target, block in base_decomp.items():
            labels = block["labels"]
            series = [
                {
                    "name": s["name"],
                    "values": [
                        float(s["values"][i]) * z.get(lbl, 0.0)
                        for i, lbl in enumerate(labels)
                    ],
                }
                for s in block["series"]
            ]
            region_decomp[target] = {"labels": labels, "series": series}
        result[region] = region_decomp
    return result


def build_simulation_options(pca_result, impact_result, cause_df) -> dict:
    if pca_result is None or impact_result is None or cause_df is None:
        return {"available": False}

    region_col = pca_result["region_column"]
    columns = pca_result["columns"]
    scales = dict(zip(columns, pca_result["standardized_scales"]))
    means = dict(zip(columns, pca_result["standardized_means"]))

    variables = [
        {"name": col, "scale": scales[col], "mean": means[col]}
        for col in columns
        if scales[col]
    ]

    derived = impact_result.get("derived_contributions", {})
    singles = impact_result.get("targets", {})
    targets = [t for t in TARGET_LABELS if t in derived]
    targets += [t for t in singles if t not in targets]

    regions = [str(r) for r in pca_result["regions"]]
    current_values = _build_current_values(cause_df, region_col, regions, [v["name"] for v in variables])

    # 要因分解は市町村ごとに算出する（傾き c_j に各市町村の標準化値 z_j(r) を掛ける）。
    base_decomp = build_decomposition(impact_result)
    decomposition = build_decomposition_by_region(base_decomp, current_values, means, scales, regions)

    return {
        "available": True,
        "region_column": region_col,
        "regions": regions,
        "targets": targets,
        "variables": variables,
        "current_values": current_values,
        "pc_labels": impact_result.get("pc_labels", {}) or {},
        "n_components": impact_result.get("n_components"),
        "decomposition": decomposition,
    }
