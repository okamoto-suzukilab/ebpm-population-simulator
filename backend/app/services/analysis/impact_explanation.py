from __future__ import annotations

from app.services.llm import PromptContract, chat_completion, register_prompt
from app.services.variable_premises import (
    Desirability,
    assess_against_reference,
    compose_premise_section,
    load_variable_premises,
)

OPENAI_MODEL = "gpt-4o-mini"
MAX_TOKEN = 900

# 各説明変数の偏回帰係数（寄与度）について、目的変数への因果を考察させるための
# システムプロンプト。ユーザーの関心（因果のメカニズム／相関の可能性／係数の妥当性）に
# 必ず答えさせる。
SYSTEM_PROMPT = (
'''
あなたは地域統計に詳しい政策アナリストです。
重回帰分析（主成分を経由した偏回帰係数）の結果について、
ある説明変数が目的変数に与える影響を、因果の観点から
日本語Markdownで考察してください。

【偏回帰係数（寄与度）の意味】
- その説明変数が1単位増えたとき、目的変数がどれだけ動くかを示す回帰係数。
- 正なら押し上げ要因、負なら押し下げ要因。
- ここでの係数は主成分を経由して算出された寄与度であり、
  単純な2変数相関ではない点に留意する。

【必ず答えること】
1. なぜそのような因果が起こり得るのか
   - 考えられるメカニズム・経路を具体的に説明する。
2. 因果ではなく相関の可能性はないか
   - 交絡因子、逆因果、見せかけの相関の可能性を検討する。
3. 因果の強さ（偏回帰係数）は妥当か
   - 提示された係数値の大きさ・符号が、常識的に見て妥当か、
     過大／過小に見えないかを論じる。
   - 同じ目的変数の他の説明変数との相対的な大きさも参考にする。

【注意】
- データに無い事実は断定しない。推測は推測として明示する。
- 統計的因果と現実の因果は異なりうることを踏まえ、断定を避け、
  「可能性がある」「考えられる」といった慎重な表現を用いる。
- 変数の良し悪しは、ユーザーが渡す『分析の前提』の望ましい向きに従う。前提にない良し悪しを推測しない。
- 『食い違いあり』の変数は、疑似相関や逆因果（例：人口当たりの指標は人口が減ると分母が小さくなって増える）の可能性を『相関にとどまる可能性』で必ず述べ、その変数を望ましくない向きへ動かす施策は提案しない。

【出力フォーマット】
以下の3見出しで、合計400〜600字程度のMarkdownを出力。

### 考えられる因果のメカニズム
### 相関にとどまる可能性
### 偏回帰係数の妥当性
'''
)

VARIABLE_PROMPT = register_prompt(PromptContract(
    name="analysis.impact.variable.v1",
    system_prompt=SYSTEM_PROMPT,
    max_tokens=MAX_TOKEN,
    temperature=0.3,
    required_headings=(
        "### 考えられる因果のメカニズム",
        "### 相関にとどまる可能性",
        "### 偏回帰係数の妥当性",
    ),
))


_AGAINST_DIRECTION_MARK = " 【向きと食い違い】"


def _compose_against_direction_instruction(variable_names: list[str]) -> str:
    # gpt-4o-mini followed the system-prompt rule alone poorly in a manual check (Issue #139),
    # so the conflicting variables are named again right next to the data.
    listed = "、".join(dict.fromkeys(variable_names))
    return (
        f"【向きと食い違い】の付いた変数（{listed}）を取り上げるときは、係数を額面どおりの効果として述べず、"
        "疑似相関や逆因果の可能性があることを明記してください。"
        "これらの変数を望ましくない向きへ動かすこと（例：医療費を増やす、施設やバス停を減らす）を、"
        "目的変数を改善する方法として述べないでください。"
    )


def _build_user_prompt(
    target: str,
    feature: str,
    coefficient: float,
    ranking: list[tuple[str, float]],
) -> str:
    catalog = load_variable_premises()
    if catalog.is_contribution_against_direction(target, feature, coefficient):
        relation = (
            f"望ましい向きとの関係: 食い違いあり（「{feature}」を望ましい向きへ動かすと、"
            f"「{target}」が望ましくない向きへ動く推定になっている）"
        )
    else:
        relation = "望ましい向きとの関係: 食い違いなし"
    lines: list[str] = [
        f"目的変数: {target}",
        f"着目する説明変数: {feature}",
        f"この説明変数の偏回帰係数（寄与度）: {coefficient:.4f}",
        relation,
        "",
        f"参考として、目的変数「{target}」に対する全説明変数の偏回帰係数（絶対値の大きい順）:",
        "",
    ]
    for name, value in ranking:
        marker = " ←着目" if name == feature else ""
        if catalog.is_contribution_against_direction(target, name, value):
            marker += _AGAINST_DIRECTION_MARK
        lines.append(f"・{name}: {value:.4f}{marker}")

    lines += ["", compose_premise_section([target, *(name for name, _ in ranking)], catalog)]
    lines.append("")
    lines.append(
        f"以上を踏まえ、説明変数「{feature}」が目的変数「{target}」に与える"
        "影響について、因果の観点からMarkdownで考察してください。"
    )
    return "\n".join(lines)


def _extract_contributions(impact_result: dict, target: str) -> dict:
    # base 目的変数は targets[target]["contributions"]、
    # 派生目的変数（人口増減率等）は derived_contributions[target] を参照。
    targets = impact_result.get("targets", {})
    if target in targets and targets[target].get("contributions"):
        return targets[target]["contributions"]

    derived = impact_result.get("derived_contributions", {})
    if target in derived:
        return derived[target]

    raise ValueError(f"目的変数「{target}」の偏回帰係数が見つかりません。")


def build_variable_explanation_dataset(impact_result: dict, target: str, feature: str) -> dict:
    contributions = _extract_contributions(impact_result, target)
    labels = contributions.get("labels", [])
    values = contributions.get("values", [])

    if feature not in labels:
        raise ValueError(f"説明変数「{feature}」が見つかりません。")

    coefficient = float(values[labels.index(feature)])
    ranking = sorted(
        ((str(name), float(val)) for name, val in zip(labels, values)),
        key=lambda item: abs(item[1]),
        reverse=True,
    )

    return {
        "target": target,
        "feature": feature,
        "coefficient": coefficient,
        "ranking": ranking,
    }


def generate_variable_explanation(
    api_key: str,
    dataset: dict,
    model: str | None = None,
) -> str:
    if not api_key or not isinstance(api_key, str):
        raise ValueError("有効なAPIキーが必要です。")

    user_prompt = _build_user_prompt(
        target=dataset["target"],
        feature=dataset["feature"],
        coefficient=dataset["coefficient"],
        ranking=dataset["ranking"],
    )
    return chat_completion(
        api_key=api_key,
        model=model or OPENAI_MODEL,
        prompt=VARIABLE_PROMPT,
        user_prompt=user_prompt,
    )


# ─── 偏回帰係数の総括的な説明（転入率・転出率・出生率・死亡率） ────────────────

BASE_TARGETS_FOR_EXPLANATION = ["転入率", "転出率", "出生率", "死亡率"]

CONTRIBUTION_SYSTEM_PROMPT = (
    "あなたは地域統計に詳しい政策アナリストです。"
    "重回帰分析（主成分経由）で得られた、各目的変数（転入率・転出率・出生率・死亡率）に対する"
    "説明変数の偏回帰係数（寄与度）の一覧を渡します。"
    "目的変数ごとに、影響が大きい説明変数を取り上げ、なぜそのような因果が起こり得るか、"
    "相関にとどまる可能性はないかを、日本語Markdownで簡潔に考察してください。"
    "断定を避け『可能性がある』『考えられる』といった慎重な表現を用いてください。"
    "各目的変数を ### 見出しで区切り、全体で600〜900字程度にまとめてください。"
    "変数の良し悪しはユーザーが渡す『分析の前提』の望ましい向きに従ってください。"
    "【向きと食い違い】の付いた変数は、疑似相関や逆因果の可能性を述べ、"
    "その変数を望ましくない向きへ動かす施策は提案しないでください。"
)

GAP_SYSTEM_PROMPT = """\
あなたは地域統計に詳しい政策アナリストです。
「理想と現実のギャップ」の散布図データをもとに、選ばれた地域について日本語Markdownで解説してください。

【用語の定義】
- 理想（推定値）: 平均的な重回帰式による推定値
- 現実（実現値）: データによる実現値
- 良し悪しは目的変数の望ましい向きで決まる。大きいほど望ましい目的変数では、現実 > 理想 は推定を上回る成果、理想 > 現実 は伸びしろを意味する。小さいほど望ましい目的変数（転出率・死亡率など）では意味が逆になり、現実 > 理想 は推定より望ましくない結果を意味する。
- 各項目の『評価』欄（現実は推定より望ましい側／望ましくない側）に必ず従い、評価と逆の言い方（例：望ましくない側の項目を『成果』と呼ぶ）をしない。
- 目的変数の望ましい向きは、ユーザーが渡す『分析の前提』に従う。

【出力フォーマット】
以下の2見出しで構成し、それぞれ2〜4文で説明する。

## 理想の方が大きい項目
（推定値 > 実現値の目的変数について説明）

## 現実の方が大きい項目
（実現値 > 推定値の目的変数について説明）

- 「強み」「弱み」「機会」「脅威」「SWOT」といった語彙は使用しない。
- データにない事実は推測しない。
- 人口増減率・社会増減率・自然増減率・転入率・転出率・出生率・死亡率に言及すること。
"""

# Discussing the premises of conflicting variables made the four-target answer about 1.5x longer
# and it hit MAX_TOKEN mid-sentence in a manual check (Issue #139), so this contract gets more room.
CONTRIBUTION_MAX_TOKENS = 1600

CONTRIBUTION_PROMPT = register_prompt(PromptContract(
    name="analysis.impact.contribution.v1",
    system_prompt=CONTRIBUTION_SYSTEM_PROMPT,
    max_tokens=CONTRIBUTION_MAX_TOKENS,
    temperature=0.3,
    required_headings=tuple(f"### {target}" for target in BASE_TARGETS_FOR_EXPLANATION),
))

GAP_PROMPT = register_prompt(PromptContract(
    name="analysis.impact.gap.v1",
    system_prompt=GAP_SYSTEM_PROMPT,
    max_tokens=MAX_TOKEN,
    temperature=0.3,
    required_headings=("## 理想の方が大きい項目", "## 現実の方が大きい項目"),
))


def _call_openai(api_key: str, prompt: PromptContract, user_prompt: str, model: str | None) -> str:
    if not api_key or not isinstance(api_key, str):
        raise ValueError("有効なAPIキーが必要です。")
    return chat_completion(
        api_key=api_key,
        model=model or OPENAI_MODEL,
        prompt=prompt,
        user_prompt=user_prompt,
    )


def generate_contribution_explanation(
    api_key: str,
    impact_result: dict,
    model: str | None = None,
) -> dict:
    """転入率・転出率・出生率・死亡率の偏回帰係数を総括的に解説する。"""
    targets = impact_result.get("targets", {})
    catalog = load_variable_premises()
    mentioned_names: list[str] = []
    against_direction_names: list[str] = []

    lines: list[str] = [
        "以下は各目的変数に対する説明変数の偏回帰係数（寄与度, |値|降順 上位）です。",
        "",
    ]
    found = False
    for target in BASE_TARGETS_FOR_EXPLANATION:
        contributions = targets.get(target, {}).get("contributions")
        if not contributions:
            continue
        found = True
        pairs = sorted(
            zip(contributions.get("labels", []), contributions.get("values", [])),
            key=lambda item: abs(item[1]),
            reverse=True,
        )[:8]
        lines.append(f"■ {target}")
        mentioned_names.append(target)
        for name, value in pairs:
            coefficient = float(value)
            is_against = catalog.is_contribution_against_direction(target, name, coefficient)
            mark = _AGAINST_DIRECTION_MARK if is_against else ""
            if is_against:
                against_direction_names.append(name)
            lines.append(f"  ・{name}: {coefficient:+.4f}{mark}")
            mentioned_names.append(name)
        lines.append("")

    if not found:
        raise ValueError("説明可能な偏回帰係数が見つかりません。先に重回帰分析を実行してください。")

    if against_direction_names:
        lines += [_compose_against_direction_instruction(against_direction_names), ""]
    lines.append(compose_premise_section(mentioned_names, catalog))
    explanation = _call_openai(api_key, CONTRIBUTION_PROMPT, "\n".join(lines), model)
    return {"explanation_a": explanation, "explanation_b": ""}


def generate_gap_explanation(
    api_key: str,
    region: str,
    fit_data: dict,
    model: str | None = None,
) -> str:
    """指定地域の『理想と現実のギャップ』を、理想優位／現実優位の2見出しで解説する。"""
    if not api_key:
        raise ValueError("有効なAPIキーが必要です。")
    if not region:
        raise ValueError("地域が指定されていません。")

    catalog = load_variable_premises()
    higher_ideal: list[str] = []
    higher_actual: list[str] = []
    mentioned_names: list[str] = []

    for target, points in fit_data.items():
        match = next((p for p in points if str(p.get("region")) == region), None)
        if match is None:
            continue
        actual = float(match["actual"])
        predicted = float(match["predicted"])
        gap = predicted - actual
        assessment = assess_against_reference(catalog.resolve_direction(target), actual, predicted)
        verdict = (
            "評価=良し悪しは判断しない"
            if assessment is Desirability.NOT_JUDGED
            else f"評価=現実は推定より{assessment.value}"
        )
        entry = f"・{target}: 理想={predicted:.3f} / 現実={actual:.3f} / 差={gap:+.3f} / {verdict}"
        mentioned_names.append(target)
        if gap > 0:
            higher_ideal.append(entry)
        else:
            higher_actual.append(entry)

    if not higher_ideal and not higher_actual:
        raise ValueError(f"地域「{region}」のデータが見つかりません。")

    lines: list[str] = [
        f"対象地域: {region}",
        "",
        "【理想（推定値）> 現実（実現値）の項目】",
    ]
    lines += higher_ideal if higher_ideal else ["（該当なし）"]
    lines += ["", "【現実（実現値）> 理想（推定値）の項目】"]
    lines += higher_actual if higher_actual else ["（該当なし）"]
    lines += [
        "",
        compose_premise_section(mentioned_names, catalog),
        "",
        "上記データをもとに、「## 理想の方が大きい項目」と「## 現実の方が大きい項目」の"
        "2見出しで構成し、人口増減率・社会増減率・自然増減率・転入率・転出率・出生率・死亡率に言及して解説してください。",
    ]

    return _call_openai(api_key, GAP_PROMPT, "\n".join(lines), model)
