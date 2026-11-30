"""Capability metadata exposed to and enforced after question planning."""

from __future__ import annotations

from dataclasses import dataclass
from types import MappingProxyType
from typing import Iterable, Mapping

from app.services.chatbot.planner.models import OperationAction, PlannerScreen
from app.services.chatbot.planner.pca_knowledge import PCA_KNOWLEDGE_ASPECTS


@dataclass(frozen=True, slots=True)
class CapabilitySpec:
    name: str
    screen: PlannerScreen
    description: str
    actions: frozenset[OperationAction]
    required_arguments: tuple[str, ...]
    output_fields: tuple[str, ...]
    limitations: tuple[str, ...]
    accepted_objects: frozenset[str] = frozenset()
    accepted_metrics: frozenset[str] = frozenset()
    accepted_aspects: frozenset[str] = frozenset()
    optional_arguments: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        for field_name in ("name", "description"):
            if not getattr(self, field_name).strip():
                raise ValueError(f"{field_name} must not be empty")
        if not self.actions:
            raise ValueError("actions must not be empty")


class CapabilityRegistry:
    """Read-only lookup table with duplicate detection at construction time."""

    __slots__ = ("_by_name",)

    def __init__(self, capabilities: Iterable[CapabilitySpec]) -> None:
        by_name: dict[str, CapabilitySpec] = {}
        for capability in capabilities:
            if capability.name in by_name:
                raise ValueError(f"duplicate capability: {capability.name}")
            by_name[capability.name] = capability
        self._by_name: Mapping[str, CapabilitySpec] = MappingProxyType(by_name)

    def get(self, name: str) -> CapabilitySpec | None:
        return self._by_name.get(name)

    def for_screen(self, screen: PlannerScreen) -> tuple[CapabilitySpec, ...]:
        return tuple(item for item in self._by_name.values() if item.screen == screen)

    def supporting(
        self,
        screen: PlannerScreen,
        action: OperationAction,
    ) -> tuple[CapabilitySpec, ...]:
        return tuple(item for item in self.for_screen(screen) if action in item.actions)

    def names(self) -> tuple[str, ...]:
        return tuple(self._by_name)


_PCA_LIMITATIONS = (
    "PCAは相関構造を要約する探索的分析であり、因果関係を示さない。",
    "主成分の符号は反転する場合がある。",
)

_IMPACT_LIMITATIONS = (
    "係数は統計モデル上の関連を示す値であり、因果効果ではない。",
    "係数の符号は他の説明変数を一定としたモデル内の方向であり、施策効果を保証しない。",
)

_IMPACT_COEFFICIENT_KIND_LIMITATION = (
    "主成分の係数（get_impact_component_coefficients が返す、目的変数を主成分スコアで回帰した偏回帰係数）と、"
    "説明変数の係数（get_impact_top_coefficients・get_impact_feature_detail が返す、主成分の係数を混合比率で"
    "説明変数に展開した値）は別物であり、取り違えない。"
)
_IMPACT_COMPONENT_COEFFICIENT_FIELDS = (
    "target",
    "target_type",
    "component",
    "label",
    "coefficient_kind",
    "coefficient",
    "unit",
    "std_err",
    "p_value",
    "direction",
)
_IMPACT_FIT_GAP_FIELDS = (
    "target",
    "region",
    "actual_percent",
    "predicted_percent",
    "gap_percent_point",
    "gap_rank",
    "region_count",
    "top_gap_regions",
)

_TWODMAP_LIMITATIONS = (
    "4象限のx軸は地域内の標準化値、y軸はImpact係数由来の寄与度である。",
    "寄与度は統計モデル上の関連を示す値であり、因果効果や施策効果ではない。",
)

_SIMULATION_LIMITATIONS = (
    "変更前と変更後はいずれも回帰モデルによる予測値であり、実測値との違いに注意する。",
    "入力条件に基づくwhat-if試算であり、政策の因果効果や実現後の効果を保証しない。",
)

_OVERVIEW_LIMITATIONS = (
    "記述統計による地域間比較であり、指標間の因果関係や施策の効果を示すものではない。",
    "偏差値は現在アップロードされているデータ内の相対位置であり、全国値や目標値ではない。",
)
_OVERVIEW_PYRAMID_FIELDS = (
    "region",
    "grouping",
    "age_group",
    "age_from",
    "age_to",
    "male_population",
    "female_population",
    "total_population",
    "male_share_ratio",
    "female_share_ratio",
    "total_share_ratio",
    "screen_location",
)
_OVERVIEW_CAUSE_FEATURE_FIELDS = (
    "region",
    "variable_type",
    "feature",
    "z_score",
    "value",
    "all_region_mean",
    "all_region_std",
    "direction",
    "abs_z_rank",
    "valid_region_count",
    "screen_location",
)
_OVERVIEW_FEATURE_RANKING_FIELDS = (
    "feature",
    "rank",
    "region",
    "value",
    "is_selected_region",
    "all_region_mean",
    "region_count",
)
SUMMARY_POLICY_LIMITATION = (
    "施策の候補は統計的な関連からの検討材料であり、実施の要否や効果を示すものではない。"
)
_SUMMARY_LIMITATIONS = (
    "各画面の分析結果を並べたものであり、指標間の因果関係や施策の効果を示すものではない。",
    "地域・目的変数・データが一致しない分析結果は併用しない。",
    SUMMARY_POLICY_LIMITATION,
)
_SUMMARY_OPEN_QUESTIONS_LIMITATIONS = _SUMMARY_LIMITATIONS + (
    "次に確認する画面の候補であり、優先して実施すべき施策を示すものではない。",
)
_OVERVIEW_METRIC_FIELDS = (
    "region",
    "metric",
    "selected_value_ratio",
    "mean_value_ratio",
    "diff_from_mean_ratio",
    "deviation_score",
    "rank",
    "region_count",
)
_OVERVIEW_MIGRATION_FIELDS = (
    "region",
    "role",
    "population",
    "total_outflow_count",
    "young_outflow_count",
    "young_male_outflow_count",
    "young_female_outflow_count",
    "total_outflow_rate_ratio",
    "young_outflow_rate_ratio",
    "young_male_outflow_rate_ratio",
    "young_female_outflow_rate_ratio",
    "young_outflow_male_share_ratio",
    "young_outflow_female_share_ratio",
    "mean_total_outflow_rate_ratio",
    "mean_young_outflow_rate_ratio",
    "total_outflow_rate_rank",
    "young_outflow_rate_rank",
    "region_count",
    "screen_location",
)

DEFAULT_CAPABILITY_REGISTRY = CapabilityRegistry(
    (
        CapabilitySpec(
            name="get_pca_screen_summary",
            screen=PlannerScreen.PCA,
            description="主成分分析画面の条件、主要結果、注意点を取得する。",
            actions=frozenset({OperationAction.SELECT, OperationAction.SUMMARIZE}),
            required_arguments=(),
            output_fields=("n_samples", "n_features", "n_components", "cautions"),
            limitations=_PCA_LIMITATIONS,
            accepted_objects=frozenset({"pca_screen"}),
        ),
        CapabilitySpec(
            name="get_pca_interpretation_guidance",
            screen=PlannerScreen.PCA,
            description=(
                "PCAの用語、結果の読み方、ラベル、符号、品質上の注意など、"
                "検証済みの一般的な解釈知識を取得する。"
            ),
            actions=frozenset({OperationAction.EXPLAIN}),
            required_arguments=("aspects",),
            output_fields=("topic", "explanation", "checkpoints"),
            limitations=(
                "一般的なPCAの解釈であり、現在のデータの個別結果を断定しない。",
                "PCAは相関構造を要約する探索的分析であり、因果関係を示さない。",
            ),
            accepted_objects=frozenset({"pca_variables", "pca_method"}),
            accepted_aspects=PCA_KNOWLEDGE_ASPECTS,
        ),
        CapabilitySpec(
            name="get_pca_component_details",
            screen=PlannerScreen.PCA,
            description="指定した主成分の寄与率、累積寄与率、ラベルを取得する。",
            actions=frozenset(
                {OperationAction.SELECT, OperationAction.EXPLAIN, OperationAction.COMPARE}
            ),
            required_arguments=("component",),
            output_fields=("component", "label", "variance_ratio", "cumulative_variance"),
            limitations=_PCA_LIMITATIONS,
            accepted_objects=frozenset({"pca_component"}),
            accepted_aspects=frozenset({"meaning", "variance", "label", "caution"}),
        ),
        CapabilitySpec(
            name="get_pca_top_features",
            screen=PlannerScreen.PCA,
            description="指定した主成分の混合比率上位を取得する。",
            actions=frozenset({OperationAction.SELECT, OperationAction.RANK}),
            required_arguments=("component", "limit"),
            output_fields=("feature", "mixing_ratio", "rank"),
            limitations=_PCA_LIMITATIONS,
            accepted_objects=frozenset({"pca_component"}),
            accepted_metrics=frozenset({"mixing_ratio"}),
        ),
        CapabilitySpec(
            name="get_pca_region_scores",
            screen=PlannerScreen.PCA,
            description="選択地域の主成分偏差値を取得する。",
            actions=frozenset({OperationAction.SELECT, OperationAction.EXPLAIN}),
            required_arguments=("region", "component"),
            output_fields=("region", "component", "deviation_score"),
            limitations=_PCA_LIMITATIONS,
            accepted_objects=frozenset({"region", "pca_component"}),
            accepted_aspects=frozenset({"score", "deviation_score", "region_feature"}),
        ),
        CapabilitySpec(
            name="get_pca_component_count_guidance",
            screen=PlannerScreen.PCA,
            description="累積寄与率に基づく主成分数の選択材料を取得する。",
            actions=frozenset({OperationAction.AGGREGATE, OperationAction.EXPLAIN}),
            required_arguments=(),
            output_fields=("selected_count", "threshold_70_count", "threshold_80_count"),
            limitations=("累積寄与率は主成分数を一意に決める基準ではない。",),
            accepted_metrics=frozenset({"cumulative_variance"}),
            accepted_aspects=frozenset({"component_count", "threshold", "guidance", "caution"}),
        ),
        CapabilitySpec(
            name="get_pca_next_step_guidance",
            screen=PlannerScreen.PCA,
            description="PCA後に進める分析と必要な準備を取得する。",
            actions=frozenset({OperationAction.RECOMMEND_NEXT}),
            required_arguments=(),
            output_fields=("next_screen", "reason", "prerequisites"),
            limitations=("次の分析候補であり、政策効果や因果関係を保証しない。",),
        ),
        CapabilitySpec(
            name="request_pca_clarification",
            screen=PlannerScreen.PCA,
            description="曖昧なPCA質問に対して確認候補を返す。",
            actions=frozenset({OperationAction.CLARIFY}),
            required_arguments=(),
            output_fields=("question", "candidates"),
            limitations=("分析対象を推測で決定しない。",),
        ),
        CapabilitySpec(
            name="get_impact_target_summary",
            screen=PlannerScreen.IMPACT,
            description="指定した目的変数のモデル概要と自由度調整済み決定係数を取得する。",
            actions=frozenset({OperationAction.SELECT, OperationAction.SUMMARIZE}),
            required_arguments=("target",),
            output_fields=(
                "target",
                "target_type",
                "adjusted_r_squared",
                "n_components",
                "coefficient_unit",
                "standardization",
            ),
            limitations=_IMPACT_LIMITATIONS + (
                "自由度調整済み決定係数は当てはまりを示し、将来予測精度を保証しない。",
            ),
            accepted_objects=frozenset({"target"}),
        ),
        CapabilitySpec(
            name="get_impact_top_coefficients",
            screen=PlannerScreen.IMPACT,
            description=(
                "指定した目的変数について、絶対値が大きい説明変数の係数を取得する。"
                "説明変数の係数は主成分の係数を混合比率で説明変数に展開した値で、主成分の係数ではない。"
                "主成分（第1主成分など）の係数は get_impact_component_coefficients で取得する。"
            ),
            actions=frozenset({OperationAction.SELECT, OperationAction.RANK}),
            required_arguments=("target", "limit"),
            output_fields=("target", "feature", "coefficient", "unit", "standardization", "rank"),
            limitations=_IMPACT_LIMITATIONS + (_IMPACT_COEFFICIENT_KIND_LIMITATION,),
            accepted_objects=frozenset({"target"}),
            accepted_metrics=frozenset({"coefficient"}),
        ),
        CapabilitySpec(
            name="get_impact_feature_detail",
            screen=PlannerScreen.IMPACT,
            description=(
                "指定した目的変数と説明変数の係数、符号、単位、標準化区分を取得する。"
                "説明変数の係数は主成分の係数を混合比率で説明変数に展開した値で、主成分の係数ではない。"
                "主成分（第1主成分など）の係数は get_impact_component_coefficients で取得する。"
            ),
            actions=frozenset({OperationAction.SELECT, OperationAction.EXPLAIN}),
            required_arguments=("target", "feature"),
            output_fields=(
                "target",
                "feature",
                "coefficient",
                "unit",
                "standardization",
                "direction",
            ),
            limitations=_IMPACT_LIMITATIONS + (_IMPACT_COEFFICIENT_KIND_LIMITATION,),
            accepted_objects=frozenset({"target", "feature"}),
            accepted_aspects=frozenset({"coefficient", "direction", "standardization", "caution"}),
        ),
        CapabilitySpec(
            name="get_impact_component_coefficients",
            screen=PlannerScreen.IMPACT,
            description=(
                "重回帰分析タブの「主成分の偏回帰係数」と同じ値を取得する。指定した目的変数について、"
                "主成分（PC1, PC2, …。第1主成分＝PC1）ごとの偏回帰係数・標準誤差・p値・ラベルを主成分の順に返す。"
                "「第2主成分の係数」など主成分の係数を聞かれたらこのツールを使う。"
            ),
            actions=frozenset({OperationAction.SELECT, OperationAction.EXPLAIN, OperationAction.RANK}),
            required_arguments=("target",),
            output_fields=_IMPACT_COMPONENT_COEFFICIENT_FIELDS,
            limitations=_IMPACT_LIMITATIONS + (
                _IMPACT_COEFFICIENT_KIND_LIMITATION,
                "社会増減率・自然増減率・人口増減率は転入率などのモデルの係数を符号付きで足した値（target_type が derived）で、"
                "独自の標準誤差・p値は無い（null）。",
                "p値は係数が0と区別できるかを示すだけで、関連の強さや因果の有無を示さない。",
                "主成分の符号は反転する場合があるため、係数の向きは主成分のラベルや混合比率と合わせて読む。",
            ),
            accepted_objects=frozenset({"impact_pc_coefficients"}),
        ),
        CapabilitySpec(
            name="get_impact_fit_gap",
            screen=PlannerScreen.IMPACT,
            description=(
                "重回帰分析タブの「理想と現実のギャップ」と同じ値を取得する。指定した目的変数について、"
                "region を指定するとその地域の実測値（現実、%）・推定値（理想、%）・差（実測値−推定値、%ポイント）と、"
                "差の絶対値の大きさの順位を返す。あわせて差の絶対値が大きい地域の上位5件を返す。"
            ),
            actions=frozenset({OperationAction.SELECT, OperationAction.EXPLAIN, OperationAction.RANK}),
            required_arguments=("target",),
            optional_arguments=("region",),
            output_fields=_IMPACT_FIT_GAP_FIELDS,
            limitations=(
                "差は「実測値 − 推定値」で、単位は%ポイント。正なら実測値が推定値（モデルの理想）より高い。",
                "実測値・推定値の単位は%（4.17 は 4.17%）で、1.0 = 100% の比率（_ratio）ではない。",
                "推定値は主成分による回帰と人口構造による2段階目の回帰を合わせた値である。",
                "転出率・死亡率のように低い方が望ましい目的変数では、実測値が推定値より高いことは望ましくない向きである。",
                "差はモデルで説明できない部分であり、地域の努力や施策の効果と断定しない。",
            ),
            accepted_objects=frozenset({"impact_fit_gap"}),
        ),
        CapabilitySpec(
            name="request_impact_clarification",
            screen=PlannerScreen.IMPACT,
            description="曖昧なImpact質問に対して確認候補を返す。",
            actions=frozenset({OperationAction.CLARIFY}),
            required_arguments=(),
            output_fields=("question", "candidates"),
            limitations=("目的変数や説明変数を推測で決定しない。",),
        ),
        CapabilitySpec(
            name="get_twodmap_axis_summary",
            screen=PlannerScreen.TWODMAP,
            description="選択地域・目的変数の4象限で使うx/y軸と境界を取得する。",
            actions=frozenset({OperationAction.SELECT, OperationAction.SUMMARIZE}),
            required_arguments=("region", "target"),
            output_fields=(
                "region",
                "target",
                "chart_name",
                "x_axis",
                "x_unit",
                "y_axis",
                "y_unit",
                "boundary",
            ),
            limitations=_TWODMAP_LIMITATIONS,
            accepted_objects=frozenset({"target", "twodmap_axes"}),
        ),
        CapabilitySpec(
            name="get_twodmap_quadrant_points",
            screen=PlannerScreen.TWODMAP,
            description="指定した象限に含まれる説明変数と座標を取得する。",
            actions=frozenset({OperationAction.SELECT, OperationAction.FILTER}),
            required_arguments=("region", "target", "quadrant"),
            output_fields=(
                "region",
                "target",
                "feature",
                "x",
                "x_unit",
                "y",
                "y_unit",
                "quadrant",
            ),
            limitations=_TWODMAP_LIMITATIONS,
            accepted_objects=frozenset({"target", "quadrant"}),
        ),
        CapabilitySpec(
            name="get_twodmap_feature_position",
            screen=PlannerScreen.TWODMAP,
            description="指定した説明変数の座標、象限、最寄与主成分を取得する。",
            actions=frozenset({OperationAction.SELECT, OperationAction.EXPLAIN}),
            required_arguments=("region", "target", "feature"),
            output_fields=(
                "region",
                "target",
                "feature",
                "x",
                "x_unit",
                "y",
                "y_unit",
                "quadrant",
                "dominant_component",
            ),
            limitations=_TWODMAP_LIMITATIONS,
            accepted_objects=frozenset({"target", "feature"}),
            accepted_aspects=frozenset(
                {"coordinates", "quadrant", "axis_meaning", "dominant_component", "caution"}
            ),
        ),
        CapabilitySpec(
            name="request_twodmap_clarification",
            screen=PlannerScreen.TWODMAP,
            description="曖昧な4象限質問に対して確認候補を返す。",
            actions=frozenset({OperationAction.CLARIFY}),
            required_arguments=(),
            output_fields=("question", "candidates"),
            limitations=("地域、目的変数、象限、説明変数を推測で決定しない。",),
        ),
        CapabilitySpec(
            name="get_simulation_before_after",
            screen=PlannerScreen.SIMULATION,
            description="選択地域・目的変数の変更前予測値、実測値、変更後試算値を取得する。",
            actions=frozenset({OperationAction.SELECT, OperationAction.SUMMARIZE}),
            required_arguments=("region", "target"),
            output_fields=(
                "region",
                "target",
                "before_predicted",
                "before_actual",
                "after",
                "delta",
                "unit",
                "prediction_type",
            ),
            limitations=_SIMULATION_LIMITATIONS,
            accepted_objects=frozenset({"target", "simulation_result"}),
        ),
        CapabilitySpec(
            name="get_simulation_changed_inputs",
            screen=PlannerScreen.SIMULATION,
            description="シミュレーションで変更した説明変数・主成分と各予測変化量を取得する。",
            actions=frozenset({OperationAction.SELECT, OperationAction.FILTER}),
            required_arguments=("region", "target", "simulation_change"),
            output_fields=(
                "region",
                "target",
                "change_type",
                "feature",
                "component",
                "label",
                "mode",
                "requested_change",
                "requested_change_unit",
                "value_before",
                "value_after",
                "value_unit",
                "model_coefficient",
                "model_input_delta",
                "model_input_scale",
                "reference_mean",
                "share_of_total",
                "prediction_delta",
                "prediction_unit",
            ),
            limitations=_SIMULATION_LIMITATIONS,
            accepted_objects=frozenset({"target", "simulation_change"}),
        ),
        CapabilitySpec(
            name="get_simulation_prediction_delta",
            screen=PlannerScreen.SIMULATION,
            description="シミュレーションによる目的変数の予測変化量と方向を取得する。",
            actions=frozenset({OperationAction.SELECT, OperationAction.EXPLAIN}),
            required_arguments=("region", "target", "aspects"),
            output_fields=(
                "region",
                "target",
                "delta",
                "unit",
                "direction",
                "prediction_type",
            ),
            limitations=_SIMULATION_LIMITATIONS,
            accepted_objects=frozenset({"target", "prediction_delta"}),
            accepted_aspects=frozenset({"delta", "direction", "prediction", "caution"}),
        ),
        CapabilitySpec(
            name="request_simulation_clarification",
            screen=PlannerScreen.SIMULATION,
            description="曖昧なSimulation質問に対して確認候補を返す。",
            actions=frozenset({OperationAction.CLARIFY}),
            required_arguments=(),
            output_fields=("question", "candidates"),
            limitations=("地域、目的変数、変更条件を推測で決定しない。",),
        ),
        CapabilitySpec(
            name="recommend_simulation_next_inputs",
            screen=PlannerScreen.SIMULATION,
            description="モデル上、次に比較検討できる説明変数の候補を取得する。",
            actions=frozenset({OperationAction.RECOMMEND_NEXT}),
            required_arguments=("region", "target"),
            output_fields=(
                "region", "target", "feature", "coefficient", "unit",
                "standardization", "already_changed", "rank",
            ),
            limitations=(
                "係数は統計モデル上の関連を示す値であり、因果効果ではない。",
                "候補は比較検討の材料であり、実施の可否や効果を保証しない。",
            ),
            accepted_objects=frozenset({"target", "simulation_next_input"}),
        ),
CapabilitySpec(
            name="get_overview_metric_summary",
            screen=PlannerScreen.OVERVIEW,
            description="選択地域の全率指標について値、全地域平均、平均との差、偏差値、順位を取得する。",
            actions=frozenset({OperationAction.SELECT, OperationAction.SUMMARIZE}),
            required_arguments=("region",),
            output_fields=_OVERVIEW_METRIC_FIELDS,
            limitations=_OVERVIEW_LIMITATIONS,
            accepted_objects=frozenset({"overview_metrics"}),
        ),
        CapabilitySpec(
            name="get_overview_region_metric",
            screen=PlannerScreen.OVERVIEW,
            description="選択地域の指定した1指標について値、全地域平均、平均との差、偏差値、順位を取得する。",
            actions=frozenset({OperationAction.SELECT, OperationAction.EXPLAIN}),
            required_arguments=("region", "metric"),
            output_fields=_OVERVIEW_METRIC_FIELDS,
            limitations=_OVERVIEW_LIMITATIONS,
            accepted_objects=frozenset({"metric"}),
            accepted_aspects=frozenset({"value", "mean_difference", "deviation_score", "rank"}),
        ),
        CapabilitySpec(
            name="get_overview_compare_diff",
            screen=PlannerScreen.OVERVIEW,
            description="UIで選択中の比較地域と選択地域の指標値、差、偏差値を取得する。",
            actions=frozenset({OperationAction.SELECT, OperationAction.COMPARE}),
            required_arguments=("region", "compare_region", "metric"),
            output_fields=(
                "region",
                "compare_region",
                "metric",
                "selected_value_ratio",
                "compare_value_ratio",
                "diff_vs_compare_ratio",
                "deviation_score",
                "compare_deviation_score",
            ),
            limitations=_OVERVIEW_LIMITATIONS,
            accepted_objects=frozenset({"metric", "compare_region"}),
        ),
        CapabilitySpec(
            name="get_overview_available_analyses",
            screen=PlannerScreen.OVERVIEW,
            description="現状把握タブで表示できる分析パネルと画面上の位置を取得する。",
            actions=frozenset({OperationAction.SUMMARIZE}),
            required_arguments=("region",),
            output_fields=("panel", "available", "screen_location", "required_sheet"),
            limitations=_OVERVIEW_LIMITATIONS,
            accepted_objects=frozenset({"overview_panels"}),
        ),
        CapabilitySpec(
            name="get_overview_migration",
            screen=PlannerScreen.OVERVIEW,
            description=(
                "現状把握タブの「県外転出状況」と同じ値を取得する。選択地域（と比較地域）の人口、"
                "全年代と15〜39才男女の県外転出数、転出数を人口で割った転出率、15〜39才転出者の男女比、"
                "転出率の全地域平均と順位を返す。地域の人口（実数・人）を答えるときもこのツールを使う。"
            ),
            actions=frozenset({OperationAction.SELECT, OperationAction.SUMMARIZE, OperationAction.COMPARE}),
            required_arguments=("region",),
            optional_arguments=("compare_region",),
            output_fields=_OVERVIEW_MIGRATION_FIELDS,
            limitations=(
                "転出率は「県外転出数 ÷ 人口」で、転入を差し引いた純流出ではない。",
                "15〜39才の転出率も分母は全年齢の人口である。",
                "順位は転出率が高い順（1位が最も高い）で、県外転出状況シートの全地域が対象である。",
                "転出先の都道府県や転出理由の内訳はデータに無い。",
                "記述統計による地域間比較であり、転出の原因や施策の効果を示すものではない。",
            ),
            accepted_objects=frozenset({"overview_migration"}),
        ),
        CapabilitySpec(
            name="get_overview_next_analysis",
            screen=PlannerScreen.OVERVIEW,
            description="現在の分析状態から次に確認する分析画面の候補を取得する。",
            actions=frozenset({OperationAction.RECOMMEND_NEXT}),
            required_arguments=("region",),
            output_fields=(
                "next_screen",
                "reason_metric",
                "reason_deviation_score",
                "prerequisite_state",
            ),
            limitations=_OVERVIEW_LIMITATIONS + (
                "次に確認する分析画面の候補であり、改善すべき指標や実施すべき施策を示すものではない。",
            ),
            accepted_objects=frozenset({"overview_next_analysis"}),
        ),
        CapabilitySpec(
            name="get_overview_population_pyramid",
            screen=PlannerScreen.OVERVIEW,
            description=(
                "現状把握タブの「人口ピラミッド」と同じ人口ピラミッドシートの値を取得する。選択地域の男女別人口を、"
                "年齢区分ごとに人数と地域総人口に対する構成比（男性・女性・男女計）で返す。"
                "grouping が「総数」の行は男女別の総人口、「年齢3区分」の行は0〜14歳・15〜64歳・65歳以上（高齢化率など）。"
                "既定では5歳階級の行も返し、grouping に「各歳」を指定すると画面の棒と同じ1歳ごとの行を返す。"
            ),
            actions=frozenset({OperationAction.SELECT, OperationAction.SUMMARIZE}),
            required_arguments=("region",),
            optional_arguments=("grouping",),
            output_fields=_OVERVIEW_PYRAMID_FIELDS,
            limitations=(
                "人数は人口ピラミッドシートの値で、人口関係データや県外転出状況シートの「人口」と一致しないことがある。",
                "構成比の分母は人口ピラミッドシートにある地域の全年齢・男女計の人数である。",
                "画面のグラフは0歳の棒を表示しないが、このツールの集計は0歳を含む。",
                "ある時点の年齢構成であり、将来の人口や人口減少の原因を示すものではない。",
            ),
            accepted_objects=frozenset({"overview_population_pyramid"}),
        ),
        CapabilitySpec(
            name="get_overview_cause_features",
            screen=PlannerScreen.OVERVIEW,
            description=(
                "現状把握タブの「特徴量の可視化」と同じ値を取得する。選択地域の人口関係データの率（目的変数）と"
                "想定される原因の各指標（説明変数）について、Z-score（(値-全地域平均)÷標準偏差）、値、平均、"
                "標準偏差、平均より高いか低いかを、画面と同じ順（目的変数・説明変数それぞれ|Z|が大きい順）で返す。"
                "目的変数の値は比率（0.0068=0.68%）、説明変数の値は指標名に書かれた単位である。"
                "「想定される原因」の指標を聞かれたら variable_type が「説明変数（想定される原因）」の行だけを見る。"
                "生活保護被保護実人員・財政力指数など、想定される原因の個別の指標の値や平均との比較もこのツールで調べる。"
            ),
            actions=frozenset({OperationAction.SELECT, OperationAction.SUMMARIZE}),
            required_arguments=("region",),
            output_fields=_OVERVIEW_CAUSE_FEATURE_FIELDS,
            limitations=(
                "Z-scoreは読み込んだデータの地域の中での相対位置で、全国値や目標値との比較ではない。",
                "平均から離れていることは、その指標が人口増減の原因であることを示さない。因果は重回帰分析などで別に検討する。",
                "人口当たり・従業者当たりなどの指標は分母の大きさに左右される（分母効果）。人口が少ない地域では値が大きく振れやすい。",
                "標準偏差が0の指標や、選択地域の値が欠けている指標は含まれない。",
            ),
            accepted_objects=frozenset({"overview_cause_features"}),
        ),
        CapabilitySpec(
            name="get_overview_feature_ranking",
            screen=PlannerScreen.OVERVIEW,
            description=(
                "現状把握タブの「特徴量の可視化」の棒をクリックすると開く市町村ランキングと同じ値を取得する。"
                "指定した指標（feature。人口関係データの率または想定される原因の指標名）について、全地域の値を"
                "大きい順に並べた順位・地域・値と、全地域平均を返す。選択地域の行は is_selected_region が true。"
                "指標名は get_overview_cause_features の feature と同じ名前を指定する。"
                "順位を答えるときは「全region_count地域中◯位」の形で、値と全地域平均も添える。"
            ),
            actions=frozenset({OperationAction.SELECT, OperationAction.SUMMARIZE}),
            required_arguments=("region", "feature"),
            output_fields=_OVERVIEW_FEATURE_RANKING_FIELDS,
            limitations=(
                "順位は値が大きい順（1位が最大）で、良し悪しの順ではない。死亡率のように小さい方が望ましい指標もある。",
                "同じ値の地域は同じ順位（小さい方の順位）になる。値が欠けている地域は含まれない。",
                "順位は人口当たり・従業者当たりなどの分母の大きさに左右される（分母効果）。",
                "ランキングは地域間の相対位置であり、指標と人口増減の因果関係や施策の効果を示すものではない。",
            ),
            accepted_objects=frozenset({"overview_feature_ranking"}),
        ),
        CapabilitySpec(
            name="get_summary_analysis_status",
            screen=PlannerScreen.SUMMARY,
            description="選択地域と目的変数について各分析画面の利用状態を取得する。",
            actions=frozenset({OperationAction.SUMMARIZE}),
            required_arguments=("region",),
            output_fields=(
                "screen", "screen_label", "status", "reason_code", "region", "target",
            ),
            limitations=_SUMMARY_LIMITATIONS,
            accepted_objects=frozenset({"summary_analysis_status"}),
        ),
        CapabilitySpec(
            name="get_summary_open_questions",
            screen=PlannerScreen.SUMMARY,
            description="未確認の分析状態と説明変数について確認先の画面を取得する。",
            actions=frozenset({OperationAction.RECOMMEND_NEXT, OperationAction.SUMMARIZE}),
            required_arguments=("region",),
            output_fields=("item", "reason_code", "next_screen", "next_screen_label", "feature"),
            limitations=_SUMMARY_OPEN_QUESTIONS_LIMITATIONS,
            accepted_objects=frozenset({"summary_open_questions"}),
        ),
        CapabilitySpec(
            name="get_summary_target_crosscheck",
            screen=PlannerScreen.SUMMARY,
            description="選択した目的変数の現状把握・重回帰・試算結果を画面横断で照合する。",
            actions=frozenset({OperationAction.SELECT, OperationAction.SUMMARIZE, OperationAction.COMPARE}),
            required_arguments=("region", "target"),
            output_fields=(
                "region", "target", "overview_status", "overview_value_ratio",
                "overview_deviation_score", "overview_rank", "overview_region_count",
                "impact_status", "impact_adjusted_r_squared", "simulation_status",
                "simulation_before_predicted", "simulation_after", "simulation_delta",
                "simulation_unit",
            ),
            limitations=_SUMMARY_LIMITATIONS,
            accepted_objects=frozenset({"target"}),
        ),
        CapabilitySpec(
            name="get_summary_feature_crosscheck",
            screen=PlannerScreen.SUMMARY,
            description="説明変数ごとに重回帰、4象限、シミュレーションの結果を照合する。",
            actions=frozenset({OperationAction.SELECT, OperationAction.RANK, OperationAction.INTERSECT}),
            required_arguments=("region", "target", "limit"),
            output_fields=(
                "region", "target", "feature",
                "impact_status", "impact_coefficient", "impact_rank", "impact_direction", "impact_unit",
                "twodmap_status", "twodmap_position", "twodmap_x", "twodmap_y",
                "simulation_status", "simulation_changed", "simulation_prediction_delta",
                "simulation_prediction_unit",
            ),
            limitations=_SUMMARY_LIMITATIONS,
            accepted_objects=frozenset({"target", "features"}),
            accepted_metrics=frozenset({"coefficient"}),
            optional_arguments=("features",),
        ),
    )
)
