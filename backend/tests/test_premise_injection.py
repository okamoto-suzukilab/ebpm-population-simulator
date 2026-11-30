from unittest.mock import patch

from app.services.analysis import impact_explanation, overview_explanation


def _overview_prompts(region_overview, causes=None, migration=None):
    with patch.object(overview_explanation, "chat_completion", return_value="解説") as completion:
        overview_explanation.generate_overview_explanation("sk-test", region_overview, causes, migration)
    kwargs = completion.call_args.kwargs
    return kwargs["user_prompt"], kwargs["prompt"].system_prompt


def _impact_user_prompt(call):
    with patch.object(impact_explanation, "chat_completion", return_value="解説") as completion:
        call()
    return completion.call_args.kwargs["user_prompt"]


DEATH_RATE_OVERVIEW = {
    "selected_region": "A町",
    "metrics": [
        {"metric": "死亡率", "selected_value": 0.02, "mean": 0.015, "rank": 1, "deviation_score": 70.0}
    ],
}


def test_overview_prompt_includes_premise_and_desirability_of_each_metric():
    user_prompt, _ = _overview_prompts(DEATH_RATE_OVERVIEW)

    assert "死亡率 — 望ましい向き: 小さいほど望ましい" in user_prompt
    assert "評価=望ましくない側" in user_prompt


def test_overview_prompt_marks_unknown_column_as_undetermined():
    causes = {
        "features": [
            {"name": "有効求人倍率", "z_score": 1.2, "raw_value": 1.5, "mean": 1.2, "value_type": "explanatory"}
        ]
    }

    user_prompt, _ = _overview_prompts(DEATH_RATE_OVERVIEW, causes)

    assert "有効求人倍率 — 望ましい向き: 一概に言えない" in user_prompt
    assert "有効求人倍率: Z=1.20 (値=1.5, 平均=1.2) 評価=良し悪しは判断しない" in user_prompt


def test_overview_prompt_includes_premises_of_out_of_prefecture_migration_rates():
    migration = {"selected": {"total_migration_rate": 0.02, "young_migration_rate": 0.01}}

    user_prompt, _ = _overview_prompts(DEATH_RATE_OVERVIEW, migration=migration)

    assert "・15~39才転出率：1.00%" in user_prompt
    assert "全年代転出率 — 望ましい向き: 小さいほど望ましい" in user_prompt
    assert "15~39才転出率 — 望ましい向き: 小さいほど望ましい" in user_prompt


def test_overview_system_prompt_requires_following_premises():
    _, system_prompt = _overview_prompts(DEATH_RATE_OVERVIEW)

    assert "分析の前提" in system_prompt


def test_gap_prompt_marks_actual_above_prediction_of_out_migration_as_undesirable():
    fit_data = {"転出率": [{"region": "A市", "actual": 0.05, "predicted": 0.04}]}

    user_prompt = _impact_user_prompt(
        lambda: impact_explanation.generate_gap_explanation("sk-test", "A市", fit_data)
    )

    assert "評価=現実は推定より望ましくない側" in user_prompt
    assert "転出率 — 望ましい向き: 小さいほど望ましい" in user_prompt


def test_gap_system_prompt_no_longer_calls_actual_above_prediction_an_achievement():
    assert "現実 > 理想: その地域は推定を上回る成果" not in impact_explanation.GAP_SYSTEM_PROMPT


def test_contribution_prompt_flags_coefficients_against_desirable_direction():
    impact_result = {
        "targets": {
            "転出率": {
                "contributions": {
                    "labels": ["国民健康保険医療費（被保険者1人当たり）（円）"],
                    "values": [-0.05],
                }
            }
        }
    }

    user_prompt = _impact_user_prompt(
        lambda: impact_explanation.generate_contribution_explanation("sk-test", impact_result)
    )

    assert "国民健康保険医療費（被保険者1人当たり）（円）: -0.0500 【向きと食い違い】" in user_prompt
    assert "国民健康保険医療費（被保険者1人当たり）（円） — 望ましい向き: 小さいほど望ましい" in user_prompt


def test_variable_prompt_states_conflict_of_focused_feature():
    impact_result = {
        "derived_contributions": {
            "人口増減率": {
                "labels": ["一般病院数（10万人当たり）", "財政力指数"],
                "values": [-0.054, 0.03],
            }
        }
    }
    dataset = impact_explanation.build_variable_explanation_dataset(
        impact_result, "人口増減率", "一般病院数（10万人当たり）"
    )

    user_prompt = _impact_user_prompt(
        lambda: impact_explanation.generate_variable_explanation("sk-test", dataset)
    )

    assert "望ましい向きとの関係: 食い違いあり" in user_prompt
    assert "・一般病院数（10万人当たり）: -0.0540 ←着目 【向きと食い違い】" in user_prompt
    assert "・財政力指数: 0.0300\n" in user_prompt


def test_contribution_prompt_names_conflicting_variables_in_its_instruction():
    impact_result = {
        "targets": {
            "転出率": {
                "contributions": {
                    "labels": ["国民健康保険医療費（被保険者1人当たり）（円）", "財政力指数"],
                    "values": [-0.05, -0.02],
                }
            }
        }
    }

    user_prompt = _impact_user_prompt(
        lambda: impact_explanation.generate_contribution_explanation("sk-test", impact_result)
    )

    assert "【向きと食い違い】の付いた変数（国民健康保険医療費（被保険者1人当たり）（円））" in user_prompt


def test_twodmap_points_against_direction_are_flagged():
    from app.services.analysis import twodmap_explanation

    dataset = {
        "region": "A市",
        "points": [{"name": "一般病院数（10万人当たり）", "x": 1.0, "y": -0.05, "quadrant": "強み×脅威"}],
    }
    with patch.object(twodmap_explanation, "chat_completion", return_value="本文") as completion:
        twodmap_explanation.generate_twodmap_explanation("sk-test", dataset, target="人口増減率")

    user_prompts = [call.kwargs["user_prompt"] for call in completion.call_args_list]
    assert any(
        "【向きと食い違い】" in prompt
        and "一般病院数（10万人当たり） — 望ましい向き: 大きいほど望ましい" in prompt
        for prompt in user_prompts
    )
    assert all("人口増減率 — 望ましい向き: 大きいほど望ましい" in prompt for prompt in user_prompts)


def _summary_user_prompt(**kwargs):
    from app.services.analysis import summary_explanation

    with patch.object(summary_explanation, "chat_completion", return_value="まとめ") as completion:
        summary_explanation.generate_summary("sk-test", "", "", "A市", **kwargs)
    return completion.call_args.kwargs["user_prompt"]


def test_summary_prompt_marks_unknown_data_column_as_undetermined():
    user_prompt = _summary_user_prompt(
        contribution_summary="有効求人倍率: +0.0300", variable_columns=["有効求人倍率"]
    )

    assert "有効求人倍率 — 望ましい向き: 一概に言えない" in user_prompt


def test_summary_prompt_includes_premises_of_variables_in_inputs():
    user_prompt = _summary_user_prompt(contribution_summary="バス停数(人口十万人あたり): -0.0601")

    assert "バス停数(人口十万人あたり) — 望ましい向き: 大きいほど望ましい" in user_prompt
    assert "死亡率 — 望ましい向き: 小さいほど望ましい" in user_prompt
    assert user_prompt.index("■ 分析の前提") < user_prompt.index("以上の分析内容をもとに")


def test_pca_label_prompt_includes_premises_of_top_loading_variables():
    from app.services.analysis import pca_labeling

    with patch.object(pca_labeling, "chat_completion", return_value='{"PC1": "人口動態"}') as completion:
        pca_labeling.generate_pc_labels("sk-test", [[0.9, 0.1]], ["死亡率", "出生率"], top_k=2)

    user_prompt = completion.call_args.kwargs["user_prompt"]
    assert "死亡率 — 望ましい向き: 小さいほど望ましい" in user_prompt
    assert "出生率 — 望ましい向き: 大きいほど望ましい" in user_prompt


def test_pca_label_prompt_warns_component_whose_same_side_mixes_desirable_directions():
    from app.services.analysis import pca_labeling

    with patch.object(pca_labeling, "chat_completion", return_value='{"PC1": "a", "PC2": "b"}') as completion:
        pca_labeling.generate_pc_labels(
            "sk-test",
            [[0.9, 0.8], [0.9, -0.8]],
            ["一般病院数（10万人当たり）", "生活保護被保護実人員（千人当たり）"],
            top_k=2,
        )

    pc1, pc2 = completion.call_args.kwargs["user_prompt"].split("■ PC2")
    assert "望ましい向きが逆の変数が同じ側に並ぶ" in pc1
    assert "望ましい向きが逆の変数が同じ側に並ぶ" not in pc2.split("■ 分析の前提")[0]


def test_twodmap_causal_and_policy_prompts_name_conflicting_variables():
    from app.services.analysis import twodmap_explanation

    dataset = {
        "region": "A市",
        "points": [{"name": "一般病院数（10万人当たり）", "x": 1.0, "y": -0.05, "quadrant": "強み×脅威"}],
    }
    with patch.object(twodmap_explanation, "chat_completion", return_value="本文") as completion:
        twodmap_explanation.generate_twodmap_explanation("sk-test", dataset, target="人口増減率")

    causal_prompt, policy_prompt = [call.kwargs["user_prompt"] for call in completion.call_args_list[4:]]
    assert "【向きと食い違い】の付いた変数（一般病院数（10万人当たり））は、因果の反転" in causal_prompt
    assert "【向きと食い違い】の付いた変数（一般病院数（10万人当たり））は、分析の前提に照らして望ましくない向きへ" in policy_prompt


def test_summary_route_marks_uploaded_column_missing_from_premises_as_undetermined():
    import pandas as pd

    from app.api.routes.summary import SummaryRequest, explain_summary
    from app.services import data_processor
    from app.services.analysis import summary_explanation

    data_processor.store_sheets(
        {"想定される原因": pd.DataFrame({"市町村": ["A市"], "有効求人倍率": [1.2]})}
    )
    request = SummaryRequest(api_key="sk-test", region="A市", contribution_summary="有効求人倍率: +0.0300")
    with patch.object(summary_explanation, "chat_completion", return_value="まとめ") as completion:
        explain_summary(request)

    assert "有効求人倍率 — 望ましい向き: 一概に言えない" in completion.call_args.kwargs["user_prompt"]


def test_overview_does_not_judge_level_of_variable_with_denominator_effect():
    causes = {
        "features": [
            {
                "name": "鉄道駅数(人口十万人あたり)",
                "z_score": 4.66,
                "raw_value": 35.7,
                "mean": 5.2,
                "value_type": "explanatory",
            }
        ]
    }

    user_prompt, _ = _overview_prompts(DEATH_RATE_OVERVIEW, causes)

    assert "評価=良し悪しは判断しない（分母効果） ※人口が少ないため高く出ている値" in user_prompt
    assert "分母効果: " in user_prompt


RAILWAY_POINT = {"name": "鉄道駅数(人口十万人あたり)", "x": 4.6, "y": 0.01, "quadrant": "強み×機会"}


def _twodmap_calls(points):
    from app.services.analysis import twodmap_explanation

    with patch.object(twodmap_explanation, "chat_completion", return_value="本文") as completion:
        twodmap_explanation.generate_twodmap_explanation(
            "sk-test", {"region": "A町", "points": points}, target="人口増減率"
        )
    return completion.call_args_list


def test_twodmap_points_with_denominator_effect_are_marked():
    user_prompts = [call.kwargs["user_prompt"] for call in _twodmap_calls([RAILWAY_POINT])]

    assert any(
        "鉄道駅数(人口十万人あたり): 標準化値=4.60 / 寄与度=0.0100 【分母効果】" in prompt
        for prompt in user_prompts
    )


def test_twodmap_system_prompt_forbids_echoing_denominator_effect_mark():
    quadrant_system_prompt = _twodmap_calls([RAILWAY_POINT])[0].kwargs["prompt"].system_prompt

    assert "【分母効果】は入力用の印" in quadrant_system_prompt


def test_pca_label_prompt_notes_component_with_denominator_effect_variables():
    from app.services.analysis import pca_labeling

    with patch.object(pca_labeling, "chat_completion", return_value='{"PC1": "a"}') as completion:
        pca_labeling.generate_pc_labels(
            "sk-test", [[0.9, 0.1]], ["鉄道駅数(人口十万人あたり)", "死亡率"], top_k=2
        )

    assert "分母効果のある変数（鉄道駅数(人口十万人あたり)）" in completion.call_args.kwargs["user_prompt"]


def test_summary_prompt_states_denominator_effect_of_mentioned_variable():
    user_prompt = _summary_user_prompt(contribution_summary="バス停数(人口十万人あたり): -0.0601")

    assert "分母効果: " in user_prompt


def test_twodmap_quadrant_prompt_names_denominator_effect_variables_at_its_end():
    quadrant_prompts = [call.kwargs["user_prompt"] for call in _twodmap_calls([RAILWAY_POINT])[:4]]

    assert any(
        prompt.endswith("人口規模の影響であることを述べてください。")
        and "【分母効果】の付いた変数（鉄道駅数(人口十万人あたり)）" in prompt
        for prompt in quadrant_prompts
    )


def test_twodmap_quadrant_prompt_forbids_lowering_variables_against_direction():
    hospital = {"name": "一般病院数（10万人当たり）", "x": 1.0, "y": -0.05, "quadrant": "強み×脅威"}

    quadrant_prompts = [call.kwargs["user_prompt"] for call in _twodmap_calls([hospital])[:4]]

    assert any(
        "【向きと食い違い】の付いた変数（一般病院数（10万人当たり））は、象限の定義にかかわらず" in prompt
        for prompt in quadrant_prompts
    )
