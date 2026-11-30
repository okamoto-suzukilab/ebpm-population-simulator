from __future__ import annotations

import unittest
from types import MappingProxyType

from pydantic import ValidationError

from app.services.chatbot.planner.execution import CapabilityExecution, OperationPlanExecution
from app.services.chatbot.planner.facts import build_capability_fact_pack
from app.services.chatbot.structured_answer import (
    PARTIAL_ANSWER_WARNING,
    STALE_CONTEXT_FALLBACK,
    SUMMARY_POLICY_LIMITATION,
    UNGROUNDED_ANSWER_FALLBACK,
    StructuredAnswerDraft,
    parse_structured_answer,
    validate_structured_answer,
)


def _fact_pack(context_version: str = "ctx-1"):
    execution = OperationPlanExecution(
        capabilities=(
            CapabilityExecution(
                capability_name="get_pca_component_details",
                arguments=MappingProxyType({"component": 1}),
                records=(
                    MappingProxyType(
                        {
                            "component": 1,
                            "label": "人口規模",
                            "variance_ratio": 0.45,
                            "cumulative_variance": 0.45,
                        }
                    ),
                ),
                limitations=("PCAは因果関係を示さない。",),
            ),
        )
    )
    return build_capability_fact_pack(execution, context_version=context_version)


def _policy_fact_pack(*, limitation: str = SUMMARY_POLICY_LIMITATION):
    execution = OperationPlanExecution(
        capabilities=(
            CapabilityExecution(
                capability_name="get_pca_component_details",
                arguments=MappingProxyType({"component": 1}),
                records=(MappingProxyType({"component": 1, "label": "人口規模"}),),
                limitations=(limitation,),
            ),
        )
    )
    return build_capability_fact_pack(execution, context_version="ctx-1")


def _guidance_fact_pack(context_version: str = "ctx-1"):
    execution = OperationPlanExecution(
        capabilities=(
            CapabilityExecution(
                capability_name="get_pca_component_count_guidance",
                arguments=MappingProxyType({}),
                records=(
                    MappingProxyType(
                        {
                            "selected_count": 3,
                            "threshold_70_count": 2,
                            "threshold_80_count": 3,
                        }
                    ),
                ),
                limitations=("累積寄与率は主成分数を一意に決める基準ではない。",),
            ),
        )
    )
    return build_capability_fact_pack(execution, context_version=context_version)


def _field_fact_pack(context_version: str = "ctx-1"):
    execution = OperationPlanExecution(
        capabilities=(
            CapabilityExecution(
                capability_name="get_pca_ranked_target_features",
                arguments=MappingProxyType(
                    {
                        "region": "水戸市",
                        "target": "人口増減率",
                        "component": 1,
                    }
                ),
                records=(
                    MappingProxyType(
                        {"feature": "人口", "mixing_ratio": 0.6, "rank": 1}
                    ),
                    MappingProxyType(
                        {"feature": "所得", "mixing_ratio": 0.4, "rank": 2}
                    ),
                ),
                limitations=("PCAは因果関係を示さない。",),
            ),
        )
    )
    return build_capability_fact_pack(execution, context_version=context_version)


def _impact_coefficient_fact_pack(context_version: str = "ctx-1"):
    execution = OperationPlanExecution(
        capabilities=(
            CapabilityExecution(
                capability_name="get_impact_feature_detail",
                arguments=MappingProxyType({"target": "転入率", "feature": "住宅"}),
                records=(
                    MappingProxyType(
                        {
                            "target": "転入率",
                            "feature": "住宅",
                            "coefficient": -0.8,
                            "unit": "%ポイント / 標準化値1単位",
                            "standardization": "PCA入力時に標準化した説明変数の1標準偏差相当",
                            "direction": "negative",
                        }
                    ),
                ),
                limitations=("係数は統計モデル上の関連を示す値であり、因果効果ではない。",),
            ),
        )
    )
    return build_capability_fact_pack(execution, context_version=context_version)


def _twodmap_fact_pack(context_version: str = "ctx-1"):
    execution = OperationPlanExecution(
        capabilities=(
            CapabilityExecution(
                capability_name="get_twodmap_feature_position",
                arguments=MappingProxyType(
                    {"region": "水戸市", "target": "人口増減率", "feature": "住宅"}
                ),
                records=(
                    MappingProxyType(
                        {
                            "region": "水戸市",
                            "target": "人口増減率",
                            "feature": "住宅",
                            "x": 1.2247448714,
                            "x_unit": "標準化値（平均0・標準偏差1）",
                            "y": 0.3,
                            "y_unit": "%ポイント / 標準化値1単位",
                            "quadrant": "強み×機会",
                            "dominant_component": 1,
                        }
                    ),
                ),
                limitations=(
                    "寄与度は統計モデル上の関連を示す値であり、因果効果や施策効果ではない。",
                ),
            ),
        )
    )
    return build_capability_fact_pack(execution, context_version=context_version)


def _simulation_change_fact_pack(context_version: str = "ctx-1"):
    records = (
        MappingProxyType({
            "region": "水戸市", "target": "人口増減率", "change_type": "feature",
            "feature": "住宅", "component": None, "label": "住宅", "mode": "percent",
            "requested_change": 10.0, "requested_change_unit": "%",
            "value_before": 20.0, "value_after": 22.0, "value_unit": None,
            "prediction_delta": 0.2, "prediction_unit": "%ポイント",
        }),
        MappingProxyType({
            "region": "水戸市", "target": "人口増減率", "change_type": "component",
            "feature": None, "component": 1, "label": "住環境", "mode": "deviation",
            "requested_change": 5.0, "requested_change_unit": "偏差値",
            "value_before": None, "value_after": None, "value_unit": None,
            "prediction_delta": 0.1, "prediction_unit": "%ポイント",
        }),
    )
    execution = OperationPlanExecution(capabilities=(CapabilityExecution(
        capability_name="get_simulation_changed_inputs",
        arguments=MappingProxyType({
            "region": "水戸市", "target": "人口増減率", "simulation_change": "scope:all"
        }),
        records=records,
        limitations=("what-if予測であり、因果効果を保証しない。",),
    ),))
    return build_capability_fact_pack(execution, context_version=context_version)


class StructuredAnswerTest(unittest.TestCase):
    def test_parses_exact_json_schema(self) -> None:
        fact_id = _fact_pack().facts[0].fact_id

        result = parse_structured_answer(
            "{"
            '"context_version":"ctx-1",'
            '"claims":[{"text":"第1主成分の寄与率は45%です。","fact_ids":["'
            + fact_id
            + '"]}],'
            '"caveats":["因果関係を示しません。"],'
            '"suggested_questions":["上位特徴量は？"]}'
        )

        self.assertIsInstance(result, StructuredAnswerDraft)
        self.assertEqual(result.claims[0].fact_ids, (fact_id,))

    def test_rejects_extra_fields_and_claims_without_fact_ids(self) -> None:
        with self.assertRaises(ValidationError):
            parse_structured_answer(
                {
                    "context_version": "ctx-1",
                    "claims": [{"text": "根拠なし", "fact_ids": [], "extra": True}],
                    "unexpected": "field",
                }
            )

    def test_accepts_all_claims_with_known_fact_ids(self) -> None:
        pack = _fact_pack()
        fact_id = pack.facts[0].fact_id
        draft = StructuredAnswerDraft(
            context_version="ctx-1",
            claims=(
                {"text": "第1主成分の寄与率は45%です。", "fact_ids": (fact_id,)},
                {"text": "ラベルは人口規模です。", "fact_ids": (fact_id,)},
            ),
        )

        result = validate_structured_answer(draft, pack, current_context_version="ctx-1")

        self.assertEqual(len(result.claims), 2)
        self.assertFalse(result.partial)
        self.assertIsNone(result.fallback_answer)
        self.assertEqual(result.fact_ids, (fact_id,))

    def test_removes_only_claim_with_unknown_fact_id(self) -> None:
        pack = _fact_pack()
        fact_id = pack.facts[0].fact_id
        draft = StructuredAnswerDraft(
            context_version="ctx-1",
            claims=(
                {"text": "確認できる記述", "fact_ids": (fact_id,)},
                {"text": "確認できない記述", "fact_ids": ("fact:unknown",)},
            ),
        )

        result = validate_structured_answer(draft, pack)

        self.assertEqual([claim.text for claim in result.claims], ["確認できる記述"])
        self.assertEqual(result.rejected_claims[0].claim_index, 1)
        self.assertEqual(result.rejected_claims[0].code, "unknown_fact_id")
        self.assertTrue(result.partial)
        self.assertEqual(result.warning, PARTIAL_ANSWER_WARNING)

    def test_removes_causal_claim_that_exceeds_cited_fact_limitations(self) -> None:
        pack = _fact_pack()
        fact_id = pack.facts[0].fact_id
        draft = StructuredAnswerDraft(
            context_version="ctx-1",
            claims=(
                {"text": "人口規模が地域差の原因です。", "fact_ids": (fact_id,)},
                {"text": "寄与率は45%ですが、因果関係は示しません。", "fact_ids": (fact_id,)},
            ),
        )

        result = validate_structured_answer(draft, pack)

        self.assertEqual([claim.text for claim in result.claims], ["寄与率は45%ですが、因果関係は示しません。"])
        self.assertEqual(result.rejected_claims[0].code, "prohibited_causal_claim")
        self.assertTrue(result.partial)

    def test_impact_coefficient_requires_unit_and_standardization_context(self) -> None:
        pack = _impact_coefficient_fact_pack()
        fact_id = pack.facts[0].fact_id
        cases = (
            (
                "目的変数は転入率、説明変数は住宅で、標準化した入力の係数は-0.8です。",
                "missing_coefficient_unit",
            ),
            (
                (
                    "目的変数は転入率、説明変数は住宅で、実数1単位あたりの係数は"
                    "-0.8%ポイント / 標準化値1単位です。"
                ),
                "incorrect_standardization_context",
            ),
        )
        for text, expected_code in cases:
            with self.subTest(expected_code=expected_code):
                draft = StructuredAnswerDraft(
                    context_version="ctx-1",
                    claims=({"text": text, "fact_ids": (fact_id,)},),
                )
                result = validate_structured_answer(draft, pack)
                self.assertEqual(result.rejected_claims[0].code, expected_code)

    def test_impact_coefficient_accepts_exact_contract(self) -> None:
        pack = _impact_coefficient_fact_pack()
        fact_id = pack.facts[0].fact_id
        draft = StructuredAnswerDraft(
            context_version="ctx-1",
            claims=(
                {
                    "text": (
                        "目的変数は転入率、説明変数は住宅で、標準化した入力の係数は"
                        "-0.8%ポイント / 標準化値1単位です。"
                    ),
                    "fact_ids": (fact_id,),
                },
            ),
        )
        result = validate_structured_answer(draft, pack)
        self.assertEqual(len(result.claims), 1)

    def test_simulation_change_relation_accepts_entity_value_and_unit_pairs(self) -> None:
        pack = _simulation_change_fact_pack()
        draft = StructuredAnswerDraft(
            context_version="ctx-1",
            claims=({
                "text": (
                    "住宅は20から22へ変更し、指定変更量は10%です。"
                    "モデル予測への個別変化量は0.2%ポイントです。"
                ),
                "fact_ids": (pack.facts[0].fact_id,),
            },),
        )

        result = validate_structured_answer(draft, pack)

        self.assertEqual(len(result.claims), 1)

    def test_simulation_component_number_is_identity_not_a_prediction_value(self) -> None:
        pack = _simulation_change_fact_pack()
        fact = pack.facts[1]
        draft = StructuredAnswerDraft(
            context_version="ctx-1",
            claims=({
                "text": "PC1（住環境）のモデル予測への個別変化量は0.1%ポイントです。",
                "fact_ids": (fact.fact_id,),
            },),
        )

        result = validate_structured_answer(draft, pack)

        self.assertEqual(len(result.claims), 1)

    def test_simulation_feature_alias_does_not_match_a_longer_unknown_name(self) -> None:
        pack = _simulation_change_fact_pack()
        draft = StructuredAnswerDraft(
            context_version="ctx-1",
            claims=({
                "text": "住宅着工の指定変更量は10%です。",
                "fact_ids": (pack.facts[0].fact_id,),
            },),
        )

        result = validate_structured_answer(draft, pack)

        self.assertEqual(result.rejected_claims[0].code, "ungrounded_feature")

    def test_simulation_change_relation_rejects_wrong_roles_units_and_order(self) -> None:
        pack = _simulation_change_fact_pack()
        fact_ids = tuple(fact.fact_id for fact in pack.facts)
        cases = (
            ("住宅の指定変更量は5偏差値です。", "cross_fact_simulation_value"),
            ("住宅の指定変更量は10偏差値です。", "incorrect_simulation_requested_change_unit"),
            ("住宅は22から20へ変更しました。", "incorrect_simulation_value_order"),
            ("住宅とPC1の指定変更量は10%です。", "ambiguous_simulation_change_entity"),
            ("人口増減率への効果は10%です。", "misused_requested_change_as_target_effect"),
        )
        for text, expected_code in cases:
            with self.subTest(text=text):
                draft = StructuredAnswerDraft(
                    context_version="ctx-1",
                    claims=({"text": text, "fact_ids": fact_ids},),
                )
                result = validate_structured_answer(draft, pack)
                self.assertEqual(result.rejected_claims[0].code, expected_code)

    def test_impact_relation_wording_grounds_target_feature_and_scale(self) -> None:
        pack = _impact_coefficient_fact_pack()
        fact_id = pack.facts[0].fact_id
        draft = StructuredAnswerDraft(
            context_version="ctx-1",
            claims=(
                {
                    "text": (
                        "転入率に対する住宅の係数は-0.8であり、"
                        "%ポイント / 標準化値1単位の尺度で示されています。"
                    ),
                    "fact_ids": (fact_id,),
                },
            ),
        )
        result = validate_structured_answer(draft, pack)
        self.assertEqual(len(result.claims), 1)

    def test_rejects_analysis_field_values_not_found_in_cited_fact(self) -> None:
        pack = _field_fact_pack()
        fact_id = pack.facts[0].fact_id
        cases = (
            ("つくば市のPC1では最上位は人口です。", "ungrounded_region"),
            ("目的変数は出生率です。", "ungrounded_target"),
            ("特徴量は住宅です。", "ungrounded_feature"),
            ("水戸市のPC2では最上位は人口です。", "ungrounded_component"),
            ("人口は第5位です。", "ungrounded_rank"),
        )

        for text, expected_code in cases:
            with self.subTest(text=text):
                draft = StructuredAnswerDraft(
                    context_version="ctx-1",
                    claims=({"text": text, "fact_ids": (fact_id,)},),
                )

                result = validate_structured_answer(draft, pack)

                self.assertEqual(result.rejected_claims[0].code, expected_code)

    def test_accepts_field_values_from_multiple_cited_facts(self) -> None:
        pack = _field_fact_pack()
        draft = StructuredAnswerDraft(
            context_version="ctx-1",
            claims=(
                {
                    "text": (
                        "水戸市のPC1で、目的変数は人口増減率です。"
                        "最上位は人口で、第2位の特徴量は所得です。"
                    ),
                    "fact_ids": tuple(fact.fact_id for fact in pack.facts),
                },
            ),
        )

        result = validate_structured_answer(draft, pack)

        self.assertEqual(len(result.claims), 1)
        self.assertEqual(result.rejected_claims, ())

    def test_general_method_fact_allows_structural_component_example(self) -> None:
        execution = OperationPlanExecution(
            capabilities=(
                CapabilityExecution(
                    capability_name="get_pca_interpretation_guidance",
                    arguments=MappingProxyType({"aspects": ("general_interpretation",)}),
                    records=(
                        MappingProxyType(
                            {
                                "topic": "PCA結果全体の読み方",
                                "explanation": "第1主成分から順に確認します。",
                                "checkpoints": ("順位だけで判断しない。",),
                            }
                        ),
                    ),
                    limitations=("一般的な説明です。",),
                ),
            )
        )
        pack = build_capability_fact_pack(execution, context_version="ctx-1")
        draft = StructuredAnswerDraft(
            context_version="ctx-1",
            claims=(
                {
                    "text": "一般には第1主成分から順に確認し、順位だけで判断しません。",
                    "fact_ids": (pack.facts[0].fact_id,),
                },
            ),
        )

        result = validate_structured_answer(draft, pack)

        self.assertEqual(len(result.claims), 1)
        self.assertEqual(result.rejected_claims, ())

    def test_rejects_additional_affirmative_causal_phrases(self) -> None:
        pack = _fact_pack()
        fact_id = pack.facts[0].fact_id
        claims = (
            "人口は地域成果へ影響を与えます。",
            "人口の増加は地域成果の改善につながります。",
            "この施策には改善効果があります。",
        )

        for text in claims:
            with self.subTest(text=text):
                result = validate_structured_answer(
                    StructuredAnswerDraft(
                        context_version="ctx-1",
                        claims=({"text": text, "fact_ids": (fact_id,)},),
                    ),
                    pack,
                )

                self.assertEqual(
                    result.rejected_claims[0].code,
                    "prohibited_causal_claim",
                )

    def test_summary_policy_assertions_are_rejected_but_qualified_claims_remain(self) -> None:
        pack = _policy_fact_pack()
        fact_id = pack.facts[0].fact_id
        assertions = (
            "施策を実施すべき",
            "施策に取り組むべき",
            "施策は有効です",
            "施策は有効である",
            "施策を優先して実施",
            "施策に優先的に取り組み",
            "施策の効果が見込める",
            "施策の効果が期待できる",
            "この施策で人口が増える",
        )

        for assertion in assertions:
            with self.subTest(assertion=assertion):
                draft = StructuredAnswerDraft(
                    context_version="ctx-1",
                    claims=({"text": assertion, "fact_ids": (fact_id,)},),
                )
                result = validate_structured_answer(draft, pack)
                self.assertEqual(result.rejected_claims[0].code, "prohibited_policy_assertion")

                qualified = StructuredAnswerDraft(
                    context_version="ctx-1",
                    claims=({"text": assertion + "とは限らない。", "fact_ids": (fact_id,)},),
                )
                qualified_result = validate_structured_answer(qualified, pack)
                self.assertEqual(qualified_result.rejected_claims, ())

    def test_summary_policy_gate_requires_exact_cited_limitation(self) -> None:
        for limitation in (
            "一般的な説明です。",
            SUMMARY_POLICY_LIMITATION + " 参考情報です。",
            "施策の効果を保証しない。",
        ):
            with self.subTest(limitation=limitation):
                pack = _policy_fact_pack(limitation=limitation)
                draft = StructuredAnswerDraft(
                    context_version="ctx-1",
                    claims=({"text": "施策を実施すべき。", "fact_ids": (pack.facts[0].fact_id,)},),
                )
                result = validate_structured_answer(draft, pack)
                self.assertEqual(result.rejected_claims, ())

    def test_summary_policy_rejection_is_per_claim_and_avoids_unrelated_words(self) -> None:
        pack = _policy_fact_pack()
        fact_id = pack.facts[0].fact_id
        draft = StructuredAnswerDraft(
            context_version="ctx-1",
            claims=(
                {"text": "施策を実施すべき。", "fact_ids": (fact_id,)},
                {"text": "有効数字を確認します。", "fact_ids": (fact_id,)},
                {"text": "有効な数値か確認します。", "fact_ids": (fact_id,)},
                {"text": "施策を実施すべきとは限らないが、推進すべき。", "fact_ids": (fact_id,)},
            ),
        )

        result = validate_structured_answer(draft, pack)

        self.assertEqual([claim.text for claim in result.claims], [
            "有効数字を確認します。", "有効な数値か確認します。"
        ])
        self.assertEqual(
            [item.code for item in result.rejected_claims],
            ["prohibited_policy_assertion", "prohibited_policy_assertion"],
        )

    def test_rejects_probabilistic_causal_wording_from_twodmap_fact(self) -> None:
        pack = _twodmap_fact_pack()
        fact_id = pack.facts[0].fact_id
        draft = StructuredAnswerDraft(
            context_version="ctx-1",
            claims=(
                {
                    "text": "住宅が増えると人口増減率が増加する可能性があります。",
                    "fact_ids": (fact_id,),
                },
            ),
        )

        result = validate_structured_answer(draft, pack)

        self.assertEqual(result.rejected_claims[0].code, "prohibited_causal_claim")

    def test_twodmap_feature_with_explicit_prefix_must_match_fact(self) -> None:
        pack = _twodmap_fact_pack()
        fact_id = pack.facts[0].fact_id
        draft = StructuredAnswerDraft(
            context_version="ctx-1",
            claims=(
                {
                    "text": "説明変数の所得は強み×機会です。",
                    "fact_ids": (fact_id,),
                },
            ),
        )

        result = validate_structured_answer(draft, pack)

        self.assertEqual(result.rejected_claims[0].code, "ungrounded_feature")

    def test_twodmap_target_without_region_prefix_must_match_fact(self) -> None:
        pack = _twodmap_fact_pack()
        fact_id = pack.facts[0].fact_id
        draft = StructuredAnswerDraft(
            context_version="ctx-1",
            claims=(
                {
                    "text": "社会増減率において、住宅が強み×機会です。",
                    "fact_ids": (fact_id,),
                },
            ),
        )

        result = validate_structured_answer(draft, pack)

        self.assertEqual(result.rejected_claims[0].code, "ungrounded_target")

    def test_all_regions_in_one_claim_must_match_cited_fact(self) -> None:
        pack = _twodmap_fact_pack()
        fact_id = pack.facts[0].fact_id
        draft = StructuredAnswerDraft(
            context_version="ctx-1",
            claims=(
                {
                    "text": "対象は水戸市で、日立市も強み×機会です。",
                    "fact_ids": (fact_id,),
                },
            ),
        )

        result = validate_structured_answer(draft, pack)

        self.assertEqual(result.rejected_claims[0].code, "ungrounded_region")

    def test_region_topic_phrases_keep_feature_subject_grounded(self) -> None:
        pack = _twodmap_fact_pack()
        fact_id = pack.facts[0].fact_id
        for text in (
            "水戸市では住宅が強み×機会です。",
            "水戸市の住宅は強み×機会です。",
        ):
            with self.subTest(text=text):
                draft = StructuredAnswerDraft(
                    context_version="ctx-1",
                    claims=({"text": text, "fact_ids": (fact_id,)},),
                )

                result = validate_structured_answer(draft, pack)

                self.assertEqual(result.rejected_claims, ())

    def test_rounded_twodmap_coordinate_still_requires_unit(self) -> None:
        pack = _twodmap_fact_pack()
        fact_id = pack.facts[0].fact_id
        draft = StructuredAnswerDraft(
            context_version="ctx-1",
            claims=(
                {
                    "text": "住宅の横軸は1.22です。",
                    "fact_ids": (fact_id,),
                },
            ),
        )

        result = validate_structured_answer(draft, pack)

        self.assertEqual(result.rejected_claims[0].code, "missing_twodmap_x_unit")

    def test_rejects_swapped_twodmap_coordinates_even_with_both_units(self) -> None:
        pack = _twodmap_fact_pack()
        fact_id = pack.facts[0].fact_id
        draft = StructuredAnswerDraft(
            context_version="ctx-1",
            claims=(
                {
                    "text": (
                        "住宅の横軸は0.3%ポイント / 標準化値1単位、"
                        "縦軸は1.22標準化値（平均0・標準偏差1）です。"
                    ),
                    "fact_ids": (fact_id,),
                },
            ),
        )

        result = validate_structured_answer(draft, pack)

        self.assertEqual(result.rejected_claims[0].code, "incorrect_twodmap_x_value")

    def test_accepts_twodmap_coordinates_with_axis_specific_units(self) -> None:
        pack = _twodmap_fact_pack()
        fact_id = pack.facts[0].fact_id
        draft = StructuredAnswerDraft(
            context_version="ctx-1",
            claims=(
                {
                    "text": (
                        "住宅の横軸は1.22標準化値（平均0・標準偏差1）、"
                        "縦軸は0.3%ポイント / 標準化値1単位です。"
                    ),
                    "fact_ids": (fact_id,),
                },
            ),
        )

        result = validate_structured_answer(draft, pack)

        self.assertEqual(len(result.claims), 1)
        self.assertEqual(result.rejected_claims, ())

    def test_allows_explicit_causal_negation_and_qualification(self) -> None:
        pack = _fact_pack()
        fact_id = pack.facts[0].fact_id
        claims = (
            "人口が地域差の原因とは断定できません。",
            "人口が地域成果へ影響を与えるとは限りません。",
            "人口が地域成果へ影響を与える可能性にとどまります。",
            "人口の増加が改善につながるとは限りません。",
        )

        for text in claims:
            with self.subTest(text=text):
                result = validate_structured_answer(
                    StructuredAnswerDraft(
                        context_version="ctx-1",
                        claims=({"text": text, "fact_ids": (fact_id,)},),
                    ),
                    pack,
                )

                self.assertEqual(len(result.claims), 1)
                self.assertEqual(result.rejected_claims, ())

    def test_removes_claim_with_number_not_found_in_its_cited_facts(self) -> None:
        pack = _fact_pack()
        fact_id = pack.facts[0].fact_id
        draft = StructuredAnswerDraft(
            context_version="ctx-1",
            claims=(
                {"text": "第1主成分の寄与率は99%です。", "fact_ids": (fact_id,)},
                {"text": "第1主成分の寄与率は45%です。", "fact_ids": (fact_id,)},
            ),
        )

        result = validate_structured_answer(draft, pack)

        self.assertEqual([claim.text for claim in result.claims], ["第1主成分の寄与率は45%です。"])
        self.assertEqual(result.rejected_claims[0].code, "ungrounded_number")

    def test_threshold_percentage_encoded_by_guidance_field_is_grounded(self) -> None:
        pack = _guidance_fact_pack()
        fact_id = pack.facts[0].fact_id
        draft = StructuredAnswerDraft(
            context_version="ctx-1",
            claims=(
                {
                    "text": "累積寄与率70%に達するのは2成分です。",
                    "fact_ids": (fact_id,),
                },
            ),
        )

        result = validate_structured_answer(draft, pack)

        self.assertEqual(len(result.claims), 1)
        self.assertEqual(result.rejected_claims, ())

    def test_returns_explicit_fallback_when_all_claims_are_invalid(self) -> None:
        pack = _fact_pack()
        draft = StructuredAnswerDraft(
            context_version="ctx-1",
            claims=({"text": "確認できない記述", "fact_ids": ("fact:unknown",)},),
        )

        result = validate_structured_answer(draft, pack)

        self.assertEqual(result.claims, ())
        self.assertEqual(result.answer, UNGROUNDED_ANSWER_FALLBACK)
        self.assertTrue(result.to_dict()["fallback"])

    def test_rejects_draft_from_stale_context(self) -> None:
        pack = _fact_pack("ctx-current")
        draft = StructuredAnswerDraft(
            context_version="ctx-old",
            claims=({"text": "古い記述", "fact_ids": (pack.facts[0].fact_id,)},),
        )

        result = validate_structured_answer(draft, pack, current_context_version="ctx-current")

        self.assertEqual(result.answer, STALE_CONTEXT_FALLBACK)
        self.assertEqual(result.rejected_claims[0].code, "stale_context")

    def test_rejects_pack_when_analysis_changed_after_fact_generation(self) -> None:
        pack = _fact_pack("ctx-before")
        draft = StructuredAnswerDraft(
            context_version="ctx-before",
            claims=(
                {"text": "生成時点では有効", "fact_ids": (pack.facts[0].fact_id,)},
            ),
        )

        result = validate_structured_answer(
            draft,
            pack,
            current_context_version="ctx-after",
        )

        self.assertEqual(result.answer, STALE_CONTEXT_FALLBACK)
        self.assertFalse(result.partial)


def _overview_compare_fact_pack(context_version: str = "ctx-1"):
    execution = OperationPlanExecution(
        capabilities=(
            CapabilityExecution(
                capability_name="get_overview_compare_diff",
                arguments=MappingProxyType({"region": "水戸市", "compare_region": "日立市", "metric": "人口増減率"}),
                records=(
                    MappingProxyType({
                        "region": "水戸市",
                        "compare_region": "日立市",
                        "metric": "人口増減率",
                        "selected_value_ratio": -0.004444,
                        "compare_value_ratio": -0.015294,
                        "diff_vs_compare_ratio": 0.01085,
                        "deviation_score": 50.3,
                        "compare_deviation_score": 35.9,
                    }),
                ),
                limitations=("記述統計による地域間比較であり、指標間の因果関係や施策の効果を示すものではない。",),
            ),
        )
    )
    return build_capability_fact_pack(execution, context_version=context_version)


class OverviewGroundingTest(unittest.TestCase):
    def test_compare_region_named_in_a_claim_is_grounded_by_the_cited_fact(self) -> None:
        pack = _overview_compare_fact_pack()
        draft = StructuredAnswerDraft(
            context_version="ctx-1",
            claims=({"text": "日立市の人口増減率は-1.53%です。", "fact_ids": (pack.facts[0].fact_id,)},),
        )

        result = validate_structured_answer(draft, pack)

        self.assertEqual(result.rejected_claims, ())

    def test_overview_metric_name_is_not_rejected_as_an_ungrounded_target(self) -> None:
        pack = _overview_compare_fact_pack()
        draft = StructuredAnswerDraft(
            context_version="ctx-1",
            claims=({"text": "水戸市の人口増減率は-0.44%です。", "fact_ids": (pack.facts[0].fact_id,)},),
        )

        result = validate_structured_answer(draft, pack)

        self.assertEqual(result.rejected_claims, ())

    def test_twodmap_target_check_is_unchanged_for_facts_without_metric(self) -> None:
        pack = _twodmap_fact_pack()
        draft = StructuredAnswerDraft(
            context_version="ctx-1",
            claims=({"text": "水戸市の自然増減率は強み×機会です。", "fact_ids": (pack.facts[0].fact_id,)},),
        )

        result = validate_structured_answer(draft, pack)

        self.assertEqual(result.rejected_claims[0].code, "ungrounded_target")


if __name__ == "__main__":
    unittest.main()
