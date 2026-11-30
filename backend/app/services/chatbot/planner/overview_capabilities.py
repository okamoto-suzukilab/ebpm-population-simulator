"""Read-only Overview capability handlers bound to one analysis snapshot."""

from __future__ import annotations

import difflib
import math
from collections.abc import Mapping, Sequence
from numbers import Integral
from typing import Any

import pandas as pd

from app.services.analysis.overview import (
    add_target_rate_columns,
    build_cause_features,
    build_feature_ranking_from_sheets,
    build_migration_overview,
    build_population_pyramid,
    build_region_overview,
)
from app.services.chatbot.planner.execution import CapabilityHandler


POPULATION_SHEET = "人口関係データ"
CAUSE_SHEET = "想定される原因"
PYRAMID_SHEET = "人口ピラミッド"
MIGRATION_SHEET = "県外転出状況"


def _finite_or_none(value: object) -> float | None:
    if value is None or isinstance(value, bool):
        return None
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return number if math.isfinite(number) else None


def _rank_or_none(value: object) -> int | None:
    return int(value) if isinstance(value, Integral) and not isinstance(value, bool) else None


def _requested_metrics(value: object) -> tuple[str, ...]:
    if isinstance(value, str):
        return (value,)
    if isinstance(value, Sequence):
        return tuple(str(item) for item in value)
    raise ValueError("metric must be a string or a sequence of strings")


def _mean_or_none(values: Sequence[float | None]) -> float | None:
    finite = [value for value in values if value is not None]
    return sum(finite) / len(finite) if finite else None


def _descending_rank(values: Sequence[float | None], value: float | None) -> int | None:
    # 画面（build_migration_overview の selected）と同じく、高い順・同順位は最小順位にする。
    if value is None:
        return None
    return 1 + sum(1 for other in values if other is not None and other > value)


def build_migration_records(
    migration_sheet: pd.DataFrame,
    region: str,
    compare_region: str | None = None,
) -> list[dict[str, object]]:
    """Return the Overview 「県外転出状況」 values for the selected and compare regions."""

    records = build_migration_overview(migration_sheet)["records"]
    by_region = {str(record["region"]): record for record in records}
    total_rates = [_finite_or_none(record["total_migration_rate"]) for record in records]
    young_rates = [_finite_or_none(record["young_migration_rate"]) for record in records]
    mean_total = _mean_or_none(total_rates)
    mean_young = _mean_or_none(young_rates)

    roles = [(region, "選択地域")]
    if compare_region and compare_region != region:
        roles.append((compare_region, "比較地域"))
    results: list[dict[str, object]] = []
    for name, role in roles:
        record = by_region.get(name)
        if record is None:
            raise ValueError(f"{name} が{MIGRATION_SHEET}シートに見つかりません。")
        total_rate = _finite_or_none(record["total_migration_rate"])
        young_rate = _finite_or_none(record["young_migration_rate"])
        results.append({
            "region": name,
            "role": role,
            "population": _finite_or_none(record["population"]),
            "total_outflow_count": _finite_or_none(record["total_migration"]),
            "young_outflow_count": _finite_or_none(record["young_total_migration"]),
            "young_male_outflow_count": _finite_or_none(record["young_male_migration"]),
            "young_female_outflow_count": _finite_or_none(record["young_female_migration"]),
            "total_outflow_rate_ratio": total_rate,
            "young_outflow_rate_ratio": young_rate,
            "young_male_outflow_rate_ratio": _finite_or_none(record["young_male_migration_rate"]),
            "young_female_outflow_rate_ratio": _finite_or_none(record["young_female_migration_rate"]),
            "young_outflow_male_share_ratio": _finite_or_none(record["male_ratio"]),
            "young_outflow_female_share_ratio": _finite_or_none(record["female_ratio"]),
            "mean_total_outflow_rate_ratio": mean_total,
            "mean_young_outflow_rate_ratio": mean_young,
            "total_outflow_rate_rank": _descending_rank(total_rates, total_rate),
            "young_outflow_rate_rank": _descending_rank(young_rates, young_rate),
            "region_count": len(records),
            "screen_location": f"現状把握タブ / 最下部「{MIGRATION_SHEET} - {region}」",
        })
    return results


PYRAMID_GROUPINGS = ("5歳階級", "各歳")
_PYRAMID_BROAD_AGE_GROUPS = ((0, 14), (15, 64), (65, None))


def _pyramid_row(
    region: str,
    grouping: str,
    age_from: int | None,
    age_to: int | None,
    male: int,
    female: int,
    region_total: int,
) -> dict[str, object]:
    if age_from is None:
        label = "総数"
    elif age_to is None:
        label = f"{age_from}歳以上"
    elif age_from == age_to:
        label = f"{age_from}歳"
    else:
        label = f"{age_from}〜{age_to}歳"
    total = male + female
    return {
        "region": region,
        "grouping": grouping,
        "age_group": label,
        "age_from": age_from,
        "age_to": age_to,
        "male_population": male,
        "female_population": female,
        "total_population": total,
        "male_share_ratio": male / region_total if region_total else None,
        "female_share_ratio": female / region_total if region_total else None,
        "total_share_ratio": total / region_total if region_total else None,
        "screen_location": f"現状把握タブ / レーダーチャートの下「人口ピラミッド - {region}」",
    }


def build_pyramid_records(pyramid_sheet: pd.DataFrame, region: str, grouping: str = "5歳階級") -> list[dict[str, object]]:
    """Aggregate the Overview 「人口ピラミッド」 values into totals and age groups."""

    if grouping not in PYRAMID_GROUPINGS:
        raise ValueError(f"grouping は {'・'.join(PYRAMID_GROUPINGS)} のいずれかで指定してください。")
    # 画面と同じ build_population_pyramid の値を使う。女性はグラフの左側に描くため負の値で返ってくる。
    ages = [
        (int(item["age_group"]), int(item["male"]), -int(item["female"]))
        for item in build_population_pyramid(pyramid_sheet, region)["data"]
    ]
    if not ages:
        raise ValueError(f"{region} の{PYRAMID_SHEET}の値がありません。")
    region_total = sum(male + female for _, male, female in ages)
    max_age = max(age for age, _, _ in ages)

    def aggregate(row_grouping: str, age_from: int | None, age_to: int | None) -> dict[str, object]:
        selected = [
            (male, female) for age, male, female in ages
            if (age_from is None or age >= age_from) and (age_to is None or age <= age_to)
        ]
        return _pyramid_row(
            region, row_grouping, age_from, age_to,
            sum(male for male, _ in selected), sum(female for _, female in selected), region_total,
        )

    records = [aggregate("総数", None, None)]
    records.extend(aggregate("年齢3区分", age_from, age_to) for age_from, age_to in _PYRAMID_BROAD_AGE_GROUPS)
    if grouping == "各歳":
        records.extend(
            _pyramid_row(region, "各歳", age, age, male, female, region_total) for age, male, female in ages
        )
    else:
        for age_from in range(0, max_age + 1, 5):
            records.append(aggregate("5歳階級", age_from, min(age_from + 4, max_age)))
    return records


def build_cause_feature_records(
    target_dataframe: pd.DataFrame,
    cause_dataframe: pd.DataFrame,
    region: str,
) -> list[dict[str, object]]:
    """Return the Overview 「特徴量の可視化」 values in the screen's order."""

    features = build_cause_features(target_dataframe, cause_dataframe, region)["features"]
    records: list[dict[str, object]] = []
    rank_by_type: dict[str, int] = {}
    for item in features:
        variable_type = str(item["variable_type"])
        rank_by_type[variable_type] = rank_by_type.get(variable_type, 0) + 1
        z_score = float(item["z_score"])
        records.append({
            "region": region,
            "variable_type": "目的変数（人口関係データの率）" if variable_type == "target" else "説明変数（想定される原因）",
            "feature": str(item["name"]),
            "z_score": z_score,
            "value": _finite_or_none(item["raw_value"]),
            "all_region_mean": _finite_or_none(item["mean"]),
            "all_region_std": _finite_or_none(item["std"]),
            "direction": "平均より高い" if z_score > 0 else "平均より低い" if z_score < 0 else "平均と同じ",
            "abs_z_rank": rank_by_type[variable_type],
            "valid_region_count": int(item["valid_region_count"]),
            "screen_location": f"現状把握タブ / 人口ピラミッドの下「特徴量の可視化 - {region}」",
        })
    return records


def build_feature_ranking_records(
    target_dataframe: pd.DataFrame,
    cause_dataframe: pd.DataFrame | None,
    feature: str,
    region: str,
) -> list[dict[str, object]]:
    """Return the Overview ranking modal values for one feature."""

    try:
        ranking = build_feature_ranking_from_sheets(
            feature, region, target_sheet=target_dataframe, explanatory_sheet=cause_dataframe,
        )
    except ValueError as exc:
        known = list(add_target_rate_columns(target_dataframe).columns)
        if cause_dataframe is not None:
            known.extend(cause_dataframe.columns)
        candidates = difflib.get_close_matches(feature, [str(name) for name in known], n=3, cutoff=0.4)
        hint = f" 近い指標名：{'、'.join(candidates)}" if candidates else ""
        raise ValueError(f"{exc}{hint}") from exc
    items = ranking["items"]
    return [
        {
            "feature": feature,
            "rank": int(item["rank"]),
            "region": str(item["region"]),
            "value": _finite_or_none(item["value"]),
            "is_selected_region": item["region"] == region,
            "all_region_mean": _finite_or_none(ranking["mean"]),
            "region_count": len(items),
        }
        for item in items
    ]


def build_overview_capability_handlers(
    dataframe: pd.DataFrame,
    *,
    sheet_names: Sequence[str],
    is_pca_ready: bool,
    is_impact_ready: bool,
    migration_sheet: pd.DataFrame | None = None,
    cause_dataframe: pd.DataFrame | None = None,
    pyramid_sheet: pd.DataFrame | None = None,
    reject_unknown_metrics: bool = False,
) -> Mapping[str, CapabilityHandler]:
    """Bind Overview handlers to one DataFrame without mutating it.

    reject_unknown_metrics=True makes metric lookups raise instead of returning an empty list
    when none of the requested metrics is a rate metric.
    """

    overviews: dict[tuple[str, str | None], dict[str, Any]] = {}
    rated_dataframe = add_target_rate_columns(dataframe)
    available_sheets = frozenset(str(name) for name in sheet_names)

    def build_cached_overview(region: str, compare_region: str | None = None) -> dict[str, Any]:
        key = (region, compare_region)
        if key not in overviews:
            overviews[key] = build_region_overview(dataframe, region, compare_region)
        return overviews[key]

    def count_valid_regions(metric: str) -> int:
        # build_region_overview は順位を dropna 後の系列で付けるので、分母も欠損を除いた件数にする。
        return int(pd.to_numeric(rated_dataframe[metric], errors="coerce").notna().sum())

    def build_metric_records(region: str, metrics: tuple[str, ...] | None) -> list[dict[str, object]]:
        records: list[dict[str, object]] = []
        for item in build_cached_overview(region)["metrics"]:
            metric = str(item["metric"])
            if metrics is not None and metric not in metrics:
                continue
            selected_value = _finite_or_none(item.get("selected_value"))
            mean_value = _finite_or_none(item.get("mean"))
            if selected_value is None or mean_value is None:
                continue
            records.append({
                "region": region,
                "metric": metric,
                "selected_value_ratio": selected_value,
                "mean_value_ratio": mean_value,
                "diff_from_mean_ratio": _finite_or_none(item.get("diff_from_mean")),
                "deviation_score": _finite_or_none(item.get("deviation_score")),
                "rank": _rank_or_none(item.get("rank")),
                "region_count": count_valid_regions(metric),
            })
        return records

    def reject_if_no_rate_metric(region: str, metrics: tuple[str, ...]) -> None:
        # 旧経路（overview_structured_chat）は空のリストを「値が無い」として確認応答に分岐し、
        # ハンドラの例外は捕まえないので、エラーにするのはエージェント経路だけにする。
        if not reject_unknown_metrics:
            return
        rate_metrics = [str(item["metric"]) for item in build_cached_overview(region)["metrics"]]
        if any(metric in rate_metrics for metric in metrics):
            return
        requested = "、".join(metrics)
        cause_columns = [] if cause_dataframe is None else [str(name) for name in cause_dataframe.columns]
        if any(metric in cause_columns for metric in metrics):
            raise ValueError(
                f"{requested} は人口関係データの率ではなく、想定される原因の指標です。"
                "値・平均との比較は get_overview_cause_features、順位は get_overview_feature_ranking で取得できます。"
            )
        candidates = list(dict.fromkeys(
            name for metric in metrics
            for name in difflib.get_close_matches(metric, rate_metrics + cause_columns, n=3, cutoff=0.4)
        ))
        hint = f" 近い指標名：{'、'.join(candidates)}" if candidates else ""
        raise ValueError(f"指標 '{requested}' が見つかりませんでした。{hint}")

    def summarize_metrics(arguments: Mapping[str, object]) -> list[dict[str, object]]:
        return build_metric_records(str(arguments["region"]), None)

    def select_region_metric(arguments: Mapping[str, object]) -> list[dict[str, object]]:
        region = str(arguments["region"])
        metrics = _requested_metrics(arguments["metric"])
        reject_if_no_rate_metric(region, metrics)
        return build_metric_records(region, metrics)

    def compare_regions(arguments: Mapping[str, object]) -> list[dict[str, object]]:
        region = str(arguments["region"])
        compare_region = str(arguments["compare_region"])
        metrics = _requested_metrics(arguments["metric"])
        reject_if_no_rate_metric(region, metrics)
        records: list[dict[str, object]] = []
        for item in build_cached_overview(region, compare_region)["metrics"]:
            metric = str(item["metric"])
            selected_value = _finite_or_none(item.get("selected_value"))
            compare_value = _finite_or_none(item.get("compare_value"))
            if metric not in metrics or selected_value is None or compare_value is None:
                continue
            records.append({
                "region": region,
                "compare_region": compare_region,
                "metric": metric,
                "selected_value_ratio": selected_value,
                "compare_value_ratio": compare_value,
                "diff_vs_compare_ratio": _finite_or_none(item.get("diff_vs_compare")),
                "deviation_score": _finite_or_none(item.get("deviation_score")),
                "compare_deviation_score": _finite_or_none(item.get("compare_deviation_score")),
            })
        return records

    def list_panels(arguments: Mapping[str, object]) -> list[dict[str, object]]:
        region = str(arguments["region"])
        has_rate_metrics = bool(build_metric_records(region, None))
        has_cause_sheets = POPULATION_SHEET in available_sheets and CAUSE_SHEET in available_sheets
        return [
            {
                "panel": "指標一覧・偏差値レーダー",
                "available": has_rate_metrics,
                "screen_location": "現状把握タブ / 「AIによる説明」の下の指標一覧表と、その下の指標ごとの比較グラフ（レーダーチャート）",
                "required_sheet": "人口関係データ（読み込んだファイルの先頭シート）",
            },
            {
                "panel": "人口ピラミッド",
                "available": PYRAMID_SHEET in available_sheets,
                "screen_location": f"現状把握タブ / レーダーチャートの下「人口ピラミッド - {region}」",
                "required_sheet": PYRAMID_SHEET,
            },
            {
                "panel": "想定される原因",
                "available": has_cause_sheets,
                "screen_location": f"現状把握タブ / 人口ピラミッドの下「特徴量の可視化 - {region}」",
                "required_sheet": f"{POPULATION_SHEET}、{CAUSE_SHEET}",
            },
            {
                "panel": "指標ランキング",
                "available": has_rate_metrics and has_cause_sheets,
                "screen_location": f"現状把握タブ / 「特徴量の可視化 - {region}」の棒をクリックすると開くランキング",
                "required_sheet": f"{POPULATION_SHEET}、{CAUSE_SHEET}",
            },
            {
                "panel": "県外転出状況",
                "available": MIGRATION_SHEET in available_sheets,
                "screen_location": f"現状把握タブ / 最下部「県外転出状況 - {region}」",
                "required_sheet": MIGRATION_SHEET,
            },
        ]

    def summarize_migration(arguments: Mapping[str, object]) -> list[dict[str, object]]:
        if migration_sheet is None:
            raise ValueError(f"「{MIGRATION_SHEET}」シートが読み込まれていません。")
        compare_region = arguments.get("compare_region")
        return build_migration_records(
            migration_sheet,
            str(arguments["region"]),
            str(compare_region) if compare_region else None,
        )

    def summarize_population_pyramid(arguments: Mapping[str, object]) -> list[dict[str, object]]:
        if pyramid_sheet is None:
            raise ValueError(f"「{PYRAMID_SHEET}」シートが読み込まれていません。人口ピラミッドには「{PYRAMID_SHEET}」シートが必要です。")
        grouping = arguments.get("grouping")
        return build_pyramid_records(pyramid_sheet, str(arguments["region"]), str(grouping) if grouping else "5歳階級")

    def require_cause_dataframe() -> pd.DataFrame:
        # 画面のパネルと同じく、二つのシートがそろっているときだけ値を返す。
        if cause_dataframe is None or POPULATION_SHEET not in available_sheets:
            raise ValueError(
                "特徴量の可視化とランキングには"
                f"「{POPULATION_SHEET}」と「{CAUSE_SHEET}」のシートが必要ですが、読み込まれていません。"
            )
        return cause_dataframe

    def summarize_cause_features(arguments: Mapping[str, object]) -> list[dict[str, object]]:
        return build_cause_feature_records(dataframe, require_cause_dataframe(), str(arguments["region"]))

    def rank_feature(arguments: Mapping[str, object]) -> list[dict[str, object]]:
        return build_feature_ranking_records(
            dataframe, require_cause_dataframe(), str(arguments["feature"]), str(arguments["region"]),
        )

    def recommend_next_analysis(arguments: Mapping[str, object]) -> dict[str, object]:
        if not is_pca_ready:
            next_screen, prerequisite_state = "主成分分析", "主成分分析は未実行です"
        elif not is_impact_ready:
            next_screen, prerequisite_state = "重回帰分析", "主成分分析は実行済みで、重回帰分析は未実行です"
        else:
            next_screen, prerequisite_state = "4象限分析", "主成分分析と重回帰分析は実行済みです"
        scored = [
            record for record in build_metric_records(str(arguments["region"]), None)
            if record["deviation_score"] is not None
        ]
        farthest = max(scored, key=lambda record: abs(float(record["deviation_score"]) - 50.0), default=None)
        return {
            "next_screen": next_screen,
            "reason_metric": None if farthest is None else farthest["metric"],
            "reason_deviation_score": None if farthest is None else farthest["deviation_score"],
            "prerequisite_state": prerequisite_state,
        }

    return {
        "get_overview_metric_summary": summarize_metrics,
        "get_overview_region_metric": select_region_metric,
        "get_overview_compare_diff": compare_regions,
        "get_overview_available_analyses": list_panels,
        "get_overview_migration": summarize_migration,
        "get_overview_next_analysis": recommend_next_analysis,
        "get_overview_population_pyramid": summarize_population_pyramid,
        "get_overview_cause_features": summarize_cause_features,
        "get_overview_feature_ranking": rank_feature,
    }

