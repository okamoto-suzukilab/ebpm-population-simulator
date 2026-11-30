from pathlib import Path
import sys

import openpyxl
import pytest

from app.services.variable_premises import (
    DENOMINATOR_EFFECT_NOTE,
    PREMISES_FILE_NAME,
    PREMISE_READING_RULES,
    DesirableDirection,
    Desirability,
    assess_against_reference,
    compose_premise_section,
    list_mentioned_variable_names,
    load_variable_premises,
    parse_variable_premises,
)

BACKEND_DIR = Path(__file__).resolve().parents[1]
FIXTURE_WORKBOOK = (
    BACKEND_DIR / "evals" / "chatbot" / "cross_screen" / "fixture" / "読み込みデータ_最新版.xlsx"
)

SAMPLE = """# 変数の定義と望ましい向き

前置きの説明は変数として扱わない。

## 転出率
- 定義: 転出数を人口で割った値。
- 望ましい向き: 小さいほど望ましい
- 解釈上の注意: 高いことは強みではない。

## 15~39才転出率
- 別名: 15～39才男女転出率, 若者転出率
- 定義: 県外への15〜39才の転出数を人口で割った値。
- 望ましい向き: 小さいほど望ましい

## 住宅地価
- 定義: 住宅地の公示地価の中央値。
- 望ましい向き: 一概に言えない

## 鉄道駅数(人口十万人あたり)
- 定義: 人口10万人当たりの鉄道駅の数。
- 望ましい向き: 大きいほど望ましい
- 分母効果: あり
"""


def test_premise_is_found_by_its_column_name():
    premise = parse_variable_premises(SAMPLE).find("転出率")

    assert premise is not None
    assert premise.definition == "転出数を人口で割った値。"
    assert premise.desirable_direction is DesirableDirection.LOWER_IS_BETTER
    assert premise.caution == "高いことは強みではない。"


def test_premise_is_found_by_any_alias():
    catalog = parse_variable_premises(SAMPLE)

    assert catalog.find("若者転出率").column_name == "15~39才転出率"
    assert catalog.find("15～39才男女転出率").column_name == "15~39才転出率"


def test_full_width_and_half_width_spellings_find_the_same_premise():
    catalog = parse_variable_premises(SAMPLE)

    assert catalog.find("15～39才転出率").column_name == "15~39才転出率"


def test_premise_without_caution_has_no_caution():
    assert parse_variable_premises(SAMPLE).find("住宅地価").caution is None


def test_variable_missing_from_premises_has_undetermined_direction():
    catalog = parse_variable_premises(SAMPLE)

    assert catalog.find("有効求人倍率") is None
    assert catalog.resolve_direction("有効求人倍率") is DesirableDirection.UNDETERMINED


@pytest.mark.parametrize(
    "broken_section",
    [
        "## 出生率\n- 定義: 出生数を人口で割った値。\n",
        "## 出生率\n- 望ましい向き: 大きいほど望ましい\n",
        "## 出生率\n- 定義: 出生数を人口で割った値。\n- 望ましい向き: 良い\n",
        "## 出生率\n- 定義: 出生数を人口で割った値。\n- 望ましい向き: 大きいほど望ましい\n- 単位: %\n",
        "## 出生率\n定義: 出生数を人口で割った値。\n- 望ましい向き: 大きいほど望ましい\n",
        "## 出生率\n- 定義: 出生数。\n- 定義: 出生数を人口で割った値。\n- 望ましい向き: 大きいほど望ましい\n",
        "## 出生率\n- 別名: 出生, , 出生割合\n- 定義: 出生数を人口で割った値。\n- 望ましい向き: 大きいほど望ましい\n",
        "## 出生率\n- 定義: 出生数を人口で割った値。\n- 望ましい向き: 大きいほど望ましい\n### 出生率の補足\n- 解釈上の注意: 小見出しの下は読まれない。\n",
        "## 出生率\n- 定義: 出生数を人口で割った値。\n- 望ましい向き: 大きいほど望ましい\n- 分母効果: なし\n",
    ],
    ids=[
        "missing-direction",
        "missing-definition",
        "unknown-direction",
        "unknown-field",
        "not-a-list-item",
        "repeated-field",
        "empty-alias",
        "sub-heading",
        "unknown-denominator-effect",
    ],
)
def test_malformed_premise_is_rejected(broken_section):
    with pytest.raises(ValueError, match="出生率"):
        parse_variable_premises(f"# 見出し\n\n{broken_section}")


def test_name_shared_by_two_premises_is_rejected():
    duplicated = SAMPLE + "\n## 若者転出率\n- 定義: 重複。\n- 望ましい向き: 小さいほど望ましい\n"

    with pytest.raises(ValueError, match="若者転出率"):
        parse_variable_premises(duplicated)


@pytest.mark.parametrize(
    ("variable_name", "expected"),
    [
        ("転入率", DesirableDirection.HIGHER_IS_BETTER),
        ("出生率", DesirableDirection.HIGHER_IS_BETTER),
        ("転出率", DesirableDirection.LOWER_IS_BETTER),
        ("死亡率", DesirableDirection.LOWER_IS_BETTER),
        ("人口増減率", DesirableDirection.HIGHER_IS_BETTER),
        ("wellbeing_主観と客観のギャップ", DesirableDirection.LOWER_IS_BETTER),
        ("生活保護被保護実人員（千人当たり）", DesirableDirection.LOWER_IS_BETTER),
        ("第2次産業就業者割合(%)", DesirableDirection.UNDETERMINED),
    ],
)
def test_shipped_premises_state_the_agreed_direction(variable_name, expected):
    # 合意した向きは Issue #139 のコメントと ADR 0003 による。
    premise = load_variable_premises().find(variable_name)

    assert premise is not None
    assert premise.desirable_direction is expected


def test_shipped_premises_cover_every_column_of_the_bundled_workbook():
    workbook = openpyxl.load_workbook(FIXTURE_WORKBOOK, read_only=True)
    cause_columns = next(workbook["想定される原因"].iter_rows(max_row=1, values_only=True))[1:]
    target_columns = ["人口増減率", "社会増減率", "自然増減率", "転入率", "転出率", "出生率", "死亡率"]
    catalog = load_variable_premises()

    missing = [name for name in [*cause_columns, *target_columns] if catalog.find(name) is None]

    assert missing == []


@pytest.mark.parametrize("spec_name", ["build.spec", "build_mac.spec"])
def test_exe_bundles_the_knowledge_directory(spec_name):
    spec = (BACKEND_DIR / spec_name).read_text(encoding="utf-8")

    assert '("knowledge", "knowledge")' in spec


def test_frozen_exe_reads_premises_from_bundled_knowledge_directory(tmp_path, monkeypatch):
    bundled_knowledge = tmp_path / "knowledge"
    bundled_knowledge.mkdir()
    (bundled_knowledge / PREMISES_FILE_NAME).write_text(SAMPLE, encoding="utf-8")
    monkeypatch.setattr(sys, "frozen", True, raising=False)
    monkeypatch.setattr(sys, "_MEIPASS", str(tmp_path), raising=False)
    load_variable_premises.cache_clear()
    try:
        catalog = load_variable_premises()
    finally:
        load_variable_premises.cache_clear()

    assert catalog.find("若者転出率").column_name == "15~39才転出率"


def test_value_above_reference_is_desirable_when_higher_is_better():
    assert (
        assess_against_reference(DesirableDirection.HIGHER_IS_BETTER, 0.02, 0.01)
        is Desirability.DESIRABLE
    )


def test_value_above_reference_is_undesirable_when_lower_is_better():
    assert (
        assess_against_reference(DesirableDirection.LOWER_IS_BETTER, 0.02, 0.01)
        is Desirability.UNDESIRABLE
    )


def test_undetermined_direction_is_not_judged():
    assert (
        assess_against_reference(DesirableDirection.UNDETERMINED, 0.02, 0.01)
        is Desirability.NOT_JUDGED
    )


@pytest.mark.parametrize("missing", [None, float("nan"), "-"])
def test_missing_or_nan_value_is_not_judged(missing):
    assert (
        assess_against_reference(DesirableDirection.HIGHER_IS_BETTER, missing, 0.01)
        is Desirability.NOT_JUDGED
    )


def test_contribution_moving_target_against_its_direction_is_flagged():
    assert load_variable_premises().is_contribution_against_direction("転出率", "出生率", 0.1)


def test_contribution_aligned_with_directions_is_not_flagged():
    assert not load_variable_premises().is_contribution_against_direction("転入率", "課税所得", 0.05)


def test_contribution_of_undetermined_variable_is_not_flagged():
    assert not load_variable_premises().is_contribution_against_direction(
        "転入率", "住宅地価_中央値（円/m2）", -0.05
    )


def test_premise_section_lists_each_premise_once_even_if_alias_is_also_given():
    section = compose_premise_section(
        ["15~39才転出率", "若者転出率"], parse_variable_premises(SAMPLE)
    )

    assert section.count("・15~39才転出率 — ") == 1
    assert "若者転出率 — " not in section


def test_premise_section_marks_undefined_variable_as_undetermined():
    section = compose_premise_section(["有効求人倍率"], parse_variable_premises(SAMPLE))

    assert "・有効求人倍率 — 望ましい向き: 一概に言えない" in section


def test_premise_section_is_empty_when_no_variable_is_given():
    assert compose_premise_section([], parse_variable_premises(SAMPLE)) == ""


def test_mentioned_premises_are_found_by_column_name_and_alias():
    catalog = parse_variable_premises(SAMPLE)

    mentioned = catalog.list_mentioned_in("住宅地価が高く、若者転出率も高い。")

    # 「若者転出率」は「転出率」も含むので、部分一致で転出率の前提も返る。
    assert [premise.column_name for premise in mentioned] == ["転出率", "15~39才転出率", "住宅地価"]


def test_premise_mentioned_twice_is_listed_once():
    catalog = parse_variable_premises(SAMPLE)

    mentioned = catalog.list_mentioned_in("住宅地価: +0.1\n住宅地価: -0.2")

    assert [premise.column_name for premise in mentioned] == ["住宅地価"]


def test_text_without_premise_names_mentions_nothing():
    assert parse_variable_premises(SAMPLE).list_mentioned_in("財政力指数: +0.03") == []


def test_unknown_data_column_in_text_is_listed_as_mentioned_name():
    names = list_mentioned_variable_names(
        "有効求人倍率: +0.03", ["有効求人倍率"], parse_variable_premises(SAMPLE)
    )

    assert names == ["有効求人倍率"]


def test_unknown_data_column_absent_from_text_is_not_listed():
    names = list_mentioned_variable_names(
        "住宅地価: +0.03", ["有効求人倍率"], parse_variable_premises(SAMPLE)
    )

    assert names == ["住宅地価"]


DENOMINATOR_EFFECT_VARIABLES = [
    "0~5歳人口1000人あたりの幼児教育施設",
    "一般病院数（10万人当たり）",
    "一般診療所数（10万人当たり）",
    "歯科診療所数（10万人当たり）",
    "老人福祉施設数（10万人当たり）",
    "障がい者福祉施設数（10万人当たり）",
    "鉄道駅数(人口十万人あたり)",
    "バス停数(人口十万人あたり)",
    "小売業_事業所数(人口十万人あたり)",
]


def test_premise_with_denominator_effect_field_has_denominator_effect():
    assert parse_variable_premises(SAMPLE).find("鉄道駅数(人口十万人あたり)").has_denominator_effect


def test_premise_without_denominator_effect_field_has_none():
    assert not parse_variable_premises(SAMPLE).find("転出率").has_denominator_effect


@pytest.mark.parametrize("variable_name", DENOMINATOR_EFFECT_VARIABLES)
def test_shipped_facility_counts_per_capita_have_denominator_effect(variable_name):
    # 合意した9変数は Issue #139 のコメント（分母効果）による。
    assert load_variable_premises().has_denominator_effect(variable_name)


@pytest.mark.parametrize(
    "variable_name",
    [
        "医師数（10万人当たり）",
        "主傷病（精神及び行動の障害）患者数（10万人当たり）",
        "生活保護被保護実人員（千人当たり）",
        "新築住宅の数(人口十万人あたり)",
        "鉄道駅数(居住可能面積1km2あたり)",
    ],
)
def test_shipped_people_counts_and_per_area_counts_have_no_denominator_effect(variable_name):
    assert not load_variable_premises().has_denominator_effect(variable_name)


def test_level_of_variable_with_denominator_effect_is_not_judged():
    level = load_variable_premises().describe_level("鉄道駅数(人口十万人あたり)", 35.7, 5.2)

    assert level == "良し悪しは判断しない（分母効果）"


def test_level_of_variable_without_denominator_effect_follows_direction():
    assert load_variable_premises().describe_level("死亡率", 0.02, 0.015) == "望ましくない側"


def test_denominator_effect_keeps_desirable_direction_for_contribution_checks():
    catalog = load_variable_premises()

    assert catalog.is_contribution_against_direction("人口増減率", "一般病院数（10万人当たり）", -0.054)


def test_premise_section_states_denominator_effect():
    section = compose_premise_section(["鉄道駅数(人口十万人あたり)"], parse_variable_premises(SAMPLE))

    assert "分母効果: " in section



@pytest.mark.parametrize(
    ("phrase", "column_name"),
    [
        ("人口当たりの鉄道駅数", "鉄道駅数(人口十万人あたり)"),
        ("面積当たりの鉄道駅数", "鉄道駅数(居住可能面積1km2あたり)"),
        ("人口当たりのバス停数", "バス停数(人口十万人あたり)"),
        ("人口当たりの小売業事業所数", "小売業_事業所数(人口十万人あたり)"),
    ],
)
def test_per_capita_and_per_area_counts_are_found_by_plain_phrases(phrase, column_name):
    # 「鉄道駅数」だけでは人口当たりか面積当たりか決まらないので、別名は「〜当たりの」を含む。
    assert load_variable_premises().find(phrase).column_name == column_name



def test_denominator_effect_note_warns_of_reverse_causality_in_contributions():
    # 分母効果は、人口当たりの指標と人口増減の関連に逆因果を生む仕組みそのものである。
    assert "逆因果" in DENOMINATOR_EFFECT_NOTE


SIGN_SAMPLE = """## 自然増減率
- 定義: 自然増減数（出生数 − 死亡数）を人口で割った値。
- 望ましい向き: 大きいほど望ましい
- プラスの意味: 自然増（出生数が死亡数を上回る）
- マイナスの意味: 自然減（死亡数が出生数を上回る）
"""


def test_premise_reads_positive_and_negative_meaning():
    premise = parse_variable_premises(SIGN_SAMPLE).find("自然増減率")

    assert premise.positive_meaning == "自然増（出生数が死亡数を上回る）"
    assert premise.negative_meaning == "自然減（死亡数が出生数を上回る）"


def test_premise_with_only_positive_meaning_is_rejected():
    only_positive = SIGN_SAMPLE.replace("- マイナスの意味: 自然減（死亡数が出生数を上回る）\n", "")

    with pytest.raises(ValueError, match="マイナスの意味"):
        parse_variable_premises(only_positive)


def test_describe_sign_of_negative_natural_change_rate_says_deaths_exceed_births():
    assert (
        load_variable_premises().describe_sign("自然増減率", -0.0055)
        == "マイナス: 自然減（死亡数が出生数を上回る）"
    )


def test_describe_sign_of_positive_social_change_rate_says_in_migration_exceeds():
    assert (
        load_variable_premises().describe_sign("社会増減率", 0.0012)
        == "プラス: 社会増（転入数が転出数を上回る）"
    )


def test_describe_sign_of_negative_population_change_rate_says_population_is_decreasing():
    assert load_variable_premises().describe_sign("人口増減率", -0.0044) == "マイナス: 人口が減っている"


@pytest.mark.parametrize(
    ("variable_name", "value"),
    [("自然増減率", 0), ("自然増減率", None), ("自然増減率", float("nan")), ("死亡率", 0.0123), ("未登録の変数", -1)],
)
def test_describe_sign_returns_none_for_zero_missing_or_undefined_meaning(variable_name, value):
    assert load_variable_premises().describe_sign(variable_name, value) is None


def test_premise_section_states_sign_meaning_of_change_rates():
    section = compose_premise_section(["自然増減率"])

    assert "符号の意味: プラスは自然増（出生数が死亡数を上回る）、マイナスは自然減（死亡数が出生数を上回る）" in section


def test_premise_section_without_sign_meaning_omits_it():
    assert "符号の意味" not in compose_premise_section(["死亡率"]).split(PREMISE_READING_RULES)[1]


def test_premise_reading_rules_tell_negative_change_rate_means_decrease():
    assert "マイナスが減少" in PREMISE_READING_RULES
