from __future__ import annotations

import re
from dataclasses import replace

from app.services.llm import PromptContract, chat_completion, register_prompt
from app.services.variable_premises import compose_premise_section, load_variable_premises

# 生成テキストから除去する括弧書きパターン
_PAREN_PATTERNS = re.compile(
    r'（(?:人口増に寄与|人口減に寄与|現状が強い|現状が弱い|[・]*){1,}[^）]*）'
)

def _strip_quadrant_parens(text: str) -> str:
    return _PAREN_PATTERNS.sub('', text).strip()

OPENAI_MODEL = "gpt-4o-mini"  # default, overridden by caller
MAX_TOKEN_PER_SECTION = 400

QUADRANT_LABELS = {
    "強み×機会": "①右上",
    "弱み×機会": "②左上",
    "弱み×脅威": "③左下",
    "強み×脅威": "④右下",
}
QUADRANT_ORDERS = ["①右上", "②左上", "③左下", "④右下"]
QUADRANT_HEADINGS = {
    "①右上": "① 右上（ポジティブ要素）",
    "②左上": "② 左上（ネガティブ要素）",
    "③左下": "③ 左下（ポジティブ要素）",
    "④右下": "④ 右下（ネガティブ要素）",
}

def _build_context(target: str) -> str:
    return f"""\
【軸の定義】
- 横軸: 標準化値（対象自治体の値が全体平均からどれだけ離れているか。0が平均、正が平均超、負が平均未満）
- 縦軸: 寄与度（その変数が増えると{target}がどれだけ変化するか。正={target}増加方向、負={target}減少方向）
- 対象指標: {target}

【象限の解釈】
- ①右上（標準化値>0 & 寄与度>0）: {target}増加に寄与し、かつスコアが平均超。ポジティブ要素。現状維持を目指す。
- ②左上（標準化値<0 & 寄与度>0）: {target}増加に寄与するが、スコアが平均未満。ネガティブ要素。
  → この変数は増強すべき変数である。スコアを平均以上に引き上げることが{target}の改善につながる。
- ③左下（標準化値<0 & 寄与度<0）: {target}減少に寄与するが、スコアが平均未満。ポジティブ要素（悪い変数が低く抑えられている）。現状維持を目指す。
- ④右下（標準化値>0 & 寄与度<0）: {target}減少に寄与し、かつスコアが平均超。ネガティブ要素。
  → この変数は抑制すべき変数である。スコアを平均以下に引き下げることが{target}の改善につながる。

【因果の向きに関する注意】
- 「〇〇当たり」「一人当たり」などの変数は、人口が減ると分母が小さくなり値が自動的に増える。
  施設数などを増やすことが人口減少を引き起こすわけではない。
  ④右下にこのような変数がある場合、「施設を減らすべき」と解釈しないこと。
- 変数の良し悪しはユーザーが渡す『分析の前提』の望ましい向きに従う。【向きと食い違い】の付いた変数は、象限の判定は寄与で行ったうえで、疑似相関や逆因果の可能性があることを述べる。その変数を望ましくない向きへ動かす施策（例：病院・バス停を減らす、医療費を増やす）は提案しない。
- 【分母効果】の付いた変数は、人口が少ない・減っている地域ほど値が高く出る。標準化値が高いことを施設や交通の充実と読まず、人口規模の影響であることを添えて述べる。
- 「強み」「弱み」「機会」「脅威」「SWOT」という語彙は使用しない。
- データにない事実は推測しない。
"""

CONTEXT = _build_context("人口増減率")  # デフォルト（後から上書き）

# System text contains target-specific context and is filled immediately before a
# call. The registry still owns sampling and output-contract metadata.
SECTION_PROMPT = register_prompt(PromptContract(
    name="analysis.twodmap.quadrant.v1",
    system_prompt="{target-specific quadrant instructions}",
    max_tokens=MAX_TOKEN_PER_SECTION,
    temperature=0.3,
))
CAUSAL_PROMPT = register_prompt(PromptContract(
    name="analysis.twodmap.causality.v1",
    system_prompt="{target-specific causality instructions}",
    max_tokens=MAX_TOKEN_PER_SECTION,
    temperature=0.3,
))
POLICY_PROMPT = register_prompt(PromptContract(
    name="analysis.twodmap.policy.v1",
    system_prompt="{target-specific policy instructions}",
    max_tokens=MAX_TOKEN_PER_SECTION,
    temperature=0.3,
))

OUTPUT_HEADINGS = (
    "## 図から読み取れること",
    *(f"### {QUADRANT_HEADINGS[label]}" for label in QUADRANT_ORDERS),
    "## 注意すべき因果関係",
    "## 推奨される施策",
)


def _call(api_key: str, prompt: PromptContract, user: str, model: str = OPENAI_MODEL) -> str:
    return chat_completion(api_key=api_key, model=model, prompt=prompt, user_prompt=user)


_AGAINST_DIRECTION_MARK = " 【向きと食い違い】"
_DENOMINATOR_EFFECT_MARK = " 【分母効果】"
_MARK_IS_INPUT_ONLY = "行末の【向きと食い違い】【分母効果】は入力用の印なので、出力にそのまま書かないこと。"


def _list_against_direction_names(pts: list, target: str) -> list[str]:
    catalog = load_variable_premises()
    return [p["name"] for p in pts if catalog.is_contribution_against_direction(target, p["name"], p["y"])]


def _compose_against_direction_instruction(variable_names: list[str], task: str) -> str:
    # gpt-4o-mini picked one of twelve flagged variables when only the marks pointed at them
    # (manual check, Issue #139), so the names are listed next to the data as well.
    if not variable_names:
        return ""
    return f"【向きと食い違い】の付いた変数（{'、'.join(variable_names)}）は、{task}"


def _compose_denominator_effect_instruction(pts: list) -> str:
    # With the context rule alone, gpt-4o-mini still called 大子町's per-capita facilities
    # 「サービスの充実度」 (manual check, Issue #139), so the names are listed at the end as well.
    catalog = load_variable_premises()
    names = [p["name"] for p in pts if catalog.has_denominator_effect(p["name"])]
    if not names:
        return ""
    return (
        f"\n\n【分母効果】の付いた変数（{'、'.join(names)}）は、人口が少ないため高く出ている値です。"
        "施設やサービス、交通が充実している・多いとは書かず、人口規模の影響であることを述べてください。"
    )


def _format_points(pts: list, target: str) -> str:
    if not pts:
        return "（該当変数なし）"
    catalog = load_variable_premises()
    lines = []
    for p in pts:
        is_against = catalog.is_contribution_against_direction(target, p["name"], p["y"])
        mark = _AGAINST_DIRECTION_MARK if is_against else ""
        if catalog.has_denominator_effect(p["name"]):
            mark += _DENOMINATOR_EFFECT_MARK
        lines.append(f"・{p['name']}: 標準化値={p['x']:.2f} / 寄与度={p['y']:.4f}{mark}")
    return "\n".join(lines)


def generate_twodmap_explanation(api_key: str, dataset: dict, model: str = OPENAI_MODEL, target: str = "人口増減率") -> str:
    if not api_key or not isinstance(api_key, str):
        raise ValueError("有効なAPIキーが必要です。")
    if not dataset or "points" not in dataset:
        raise ValueError("2Dマップデータが空です。")

    region = dataset["region"]
    points = dataset["points"]

    valid_points = [p for p in points if p["quadrant"]]
    valid_points.sort(key=lambda d: abs(d["x"]) * abs(d["y"]), reverse=True)

    quadrant_map: dict[str, list] = {q: [] for q in QUADRANT_ORDERS}
    for p in valid_points[:40]:
        label = QUADRANT_LABELS.get(p["quadrant"], "")
        if label in quadrant_map:
            quadrant_map[label].append(p)

    context = _build_context(target)

    # 各象限の「読み取れること」を個別生成
    section_sys = (
        f"あなたは地域統計の政策アナリストです。\n{context}\n"
        "与えられた象限の変数データについて、その象限がポジティブ要素かネガティブ要素かの観点から"
        "読み取れることを1〜3文の日本語で述べてください。"
        "見出しや箇条書きは不要。本文のみ出力。"
        "象限名（①右上・②左上など）や括弧書きの説明（「人口増に寄与」「現状が強い」など）は出力しないこと。"
        f"{_MARK_IS_INPUT_ONLY}"
    )
    section_prompt = replace(SECTION_PROMPT, system_prompt=section_sys)

    quadrant_nature = {
        "①右上": f"ポジティブ要素（{target}増加に寄与し、スコアが平均超）",
        "②左上": f"ネガティブ要素（{target}増加に寄与するが、スコアが平均未満）",
        "③左下": f"ポジティブ要素（{target}減少に寄与するが、スコアが平均未満に抑えられている）",
        "④右下": f"ネガティブ要素（{target}減少に寄与し、スコアが平均超）",
    }

    quadrant_texts: dict[str, str] = {}
    for q_label in QUADRANT_ORDERS:
        pts = quadrant_map[q_label]
        nature = quadrant_nature.get(q_label, "")
        premise_section = compose_premise_section([target, *(p["name"] for p in pts)])
        user = (
            f"対象地域: {region}\n対象指標: {target}\n象限: {q_label}（{nature}）\n\n"
            f"{_format_points(pts, target)}\n\n{premise_section}"
            f"{_compose_denominator_effect_instruction(pts)}"
        )
        quadrant_against_instruction = _compose_against_direction_instruction(
            _list_against_direction_names(pts, target),
            "象限の定義にかかわらず、引き下げる・抑制すべきとは書かず、疑似相関や逆因果の可能性を述べてください。",
        )
        if quadrant_against_instruction:
            user += f"\n\n{quadrant_against_instruction}"
        quadrant_texts[q_label] = _strip_quadrant_parens(_call(api_key, section_prompt, user, model))

    # 注意すべき因果関係を生成
    causal_sys = (
        "あなたは地域統計の政策アナリストです。\n"
            "以下の説明変数の中から、因果の向きが反転している可能性がある変数を特定してください。\n"
            "\n"
            "【対象となる変数】\n"
            "「施設数÷総人口」「〇〇数÷人口」のように、総人口を分母として割って計算される値。\n"
            "人口が減少すると分母が小さくなるため、施設数などの実数が変わらなくても値が自動的に増える。\n"
            "このような変数は、人口減少の『原因』ではなく『結果』として値が増えている可能性がある。\n"
            "\n"
            "【対象外の変数】\n"
            "「一人あたりの課税所得」「平均賃金」のように、個人の平均値を意味するデータは対象外。\n"
            "これらは人口の増減で自動的に変化するわけではないため、因果の反転は生じにくい。\n"
            "\n"
            "該当する変数名を挙げ、なぜ因果が反転している可能性があるかを簡潔に説明してください。\n"
            "該当変数がなければ「特に該当なし。」のみ出力してください。該当がある場合は「特に該当なし。」を出力しないこと。\n"
            "見出しや箇条書きは不要。本文のみ出力。"
            "括弧書きの象限説明（「人口増に寄与」「現状が強い」など）は出力しないこと。"
            "【向きと食い違い】の付いた変数は、因果が反転している可能性の候補として優先して検討する。"
            f"{_MARK_IS_INPUT_ONLY}"
    )
    all_data = "\n\n".join(
        f"【{q}】\n{_format_points(quadrant_map[q], target)}" for q in QUADRANT_ORDERS
    )
    shown_points = [p for q in QUADRANT_ORDERS for p in quadrant_map[q]]
    all_premises = compose_premise_section([target, *(p["name"] for p in shown_points)])
    against_direction_names = _list_against_direction_names(shown_points, target)
    causal_instruction = _compose_against_direction_instruction(
        against_direction_names, "因果の反転や疑似相関の候補として必ず取り上げてください。"
    )
    policy_instruction = _compose_against_direction_instruction(
        against_direction_names,
        "分析の前提に照らして望ましくない向きへ動かす施策を提案しないでください。",
    )
    causal_text = _strip_quadrant_parens(_call(
        api_key,
        replace(CAUSAL_PROMPT, system_prompt=causal_sys),
        f"対象地域: {region}\n対象指標: {target}\n\n{all_data}\n\n{all_premises}\n\n{causal_instruction}",
        model,
    ))

    # 推奨施策を生成
    policy_sys = (
        f"あなたは地域統計の政策アナリストです。\n{context}\n"
            "以下の4象限データをもとに、人口を増やす（減らさない）ための優先施策を"
            "Markdownの箇条書き（- ）で3〜5項目、日本語で具体的に列挙してください。"
            "各項目は1〜2文で簡潔に。見出しは不要。箇条書きのみ出力。"
            "括弧書きの象限説明（「人口増に寄与」「現状が強い」など）は出力しないこと。"
            f"{_MARK_IS_INPUT_ONLY}"
    )
    policy_text = _strip_quadrant_parens(_call(
        api_key,
        replace(POLICY_PROMPT, system_prompt=policy_sys),
        f"対象地域: {region}\n対象指標: {target}\n\n{all_data}\n\n{all_premises}\n\n{policy_instruction}",
        model,
    ))

    # 固定フォーマットで結合
    parts = ["## 図から読み取れること", ""]
    for q_label in QUADRANT_ORDERS:
        heading = QUADRANT_HEADINGS[q_label]
        parts.append(f"### {heading}")
        parts.append(quadrant_texts[q_label])
        parts.append("")
    parts.append("---")
    parts.append("")
    parts.append("## 注意すべき因果関係")
    parts.append("")
    parts.append(causal_text)
    parts.append("")
    parts.append("---")
    parts.append("")
    parts.append("## 推奨される施策")
    parts.append("")
    parts.append(policy_text)

    return "\n".join(parts)
