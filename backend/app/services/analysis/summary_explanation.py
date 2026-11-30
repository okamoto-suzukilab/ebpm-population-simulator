from __future__ import annotations

from collections.abc import Sequence

from app.services.llm import PromptContract, chat_completion, register_prompt
from app.services.variable_premises import (
    VariablePremiseCatalog,
    compose_premise_section,
    list_mentioned_variable_names,
    load_variable_premises,
)

OPENAI_MODEL = "gpt-4o-mini"  # default, overridden by caller
MAX_TOKENS = 6000

SYSTEM_PROMPT = """\
あなたは地域統計に詳しい政策アナリストです。
提供された分析結果（現状把握・4象限分析）をもとに、
人口減少対策の施策を日本語Markdownで整理してください。

【出力フォーマット】
以下の2つの見出しで構成してください。

## 分析から読み取れること

以下の2つの小見出しを**必ず両方出力すること**（省略・統合は不可）。
データから直接読み取れることのみを箇条書きで簡潔に整理する。
データに根拠のない推測・一般論は出力しないこと。各項目は具体的な変数名・数値・象限を根拠として述べること。

### 目的変数
転入率・転出率・出生率・死亡率・社会増減率・自然増減率・人口増減率について、
対象地域の現状を箇条書きで述べる（4〜6項目）。
実測値・平均・偏差値・評価は、ユーザーが渡す【目的変数の実測値】の値だけを使うこと。
増減率は、プラスが増加、マイナスが減少を表す。データ行に書かれた符号の意味（自然減など）のとおりに述べ、逆の意味で書かないこと。
「高い」「低い」は平均との比較として述べ、評価（望ましい側／望ましくない側）と食い違う良し悪しを書かないこと。
【目的変数の実測値】が渡されていない指標は、水準の高低や良し悪しを述べないこと。
前提の「解釈上の注意」（死亡率は粗死亡率で、健康水準だけを表すとは限らない 等）に反する解釈をしないこと。
標準化値・象限の位置の表記は使用しないこと。

### 説明変数
重回帰分析の寄与度（偏回帰係数）が大きい説明変数を中心に、
対象地域の標準化値と偏回帰係数の符号を組み合わせて実質的な影響を箇条書きで述べる（4〜6項目）。
各変数について「偏回帰係数の符号×標準化値の正負」から実際に人口動態へ与えている影響方向を明示すること。

## 考えられる施策

提供された分析データ（重回帰係数の寄与度・4象限分析・現状把握）に直接根拠を持つ施策のみを列挙する。
データに根拠のない一般論・汎用施策は出力しないこと。
以下の7つの小見出しを**必ずすべて出力すること**（省略・統合・順序変更は不可）。各小見出しに**3項目以上**の施策を示すこと：

### 転入率
対象地域の転入率の現状（標準化値・象限・偏回帰係数の符号）を根拠として、転入率の向上に寄与する具体的な施策を**3項目以上**列挙する。

### 転出率
対象地域の転出率の現状（標準化値・象限・偏回帰係数の符号）を根拠として、転出率の抑制に寄与する具体的な施策を**3項目以上**列挙する。

### 出生率
対象地域の出生率の現状（標準化値・象限・偏回帰係数の符号）を根拠として、出生率の向上に寄与する具体的な施策を**3項目以上**列挙する。

### 死亡率
対象地域の死亡率の現状（標準化値・象限・偏回帰係数の符号）を根拠として、死亡率の抑制に寄与する具体的な施策を**3項目以上**列挙する。

### 人口増減率
人口増減率の改善に直接寄与する施策を**3項目以上**列挙する。

### 社会増減率
転入率の向上または転出率の抑制に寄与する施策を**3項目以上**列挙する。

### 自然増減率
出生率の向上または死亡率の抑制に寄与する施策を**3項目以上**列挙する。

各施策は以下の形式で記述すること：
- **施策名**: 具体的な実現方法（1〜2文）。**理由**: 寄与度の符号や象限の位置など、分析結果のどの数値・変数が根拠かを明示（1〜2文）。

【注意事項】
- 重回帰分析の寄与度（偏回帰係数の符号）を必ず考慮すること。
  正の寄与度の変数は増やすことで人口増に寄与し、負の寄与度の変数は増やすと人口減につながる。
- 変数の良し悪しは、ユーザーが渡す『分析の前提』の望ましい向きに従うこと。寄与の符号と望ましい向きが食い違う変数（例：人口当たりの病院数が多いほど人口増減率が低い）は、疑似相関や逆因果の可能性を理由に添えて扱い、その変数を望ましくない向きへ動かす施策（病院を減らす、医療費を増やす等）は提案しないこと。
- 「### 目的変数」で各指標の現状を述べるときは、望ましい向きに照らして良し悪しを判断すること（例：死亡率・転出率は低いほど望ましい）。
- 施策の理由は、具体的な変数名・寄与度の符号・象限の位置など分析結果の数値を根拠として明示すること。
- 分析データに根拠のない一般論・汎用施策（例：「移住促進」「子育て支援の充実」など、どの自治体にも当てはまるもの）は出力しないこと。
- 「強み」「弱み」「機会」「脅威」「SWOT」は使用しない。
- データにない事実は推測しない。
- 施策は具体的かつ実現可能なものを挙げること。
"""

PROMPT = register_prompt(PromptContract(
    name="analysis.summary.v1",
    system_prompt=SYSTEM_PROMPT,
    max_tokens=MAX_TOKENS,
    temperature=0.4,
    required_headings=(
        "## 分析から読み取れること",
        "### 目的変数",
        "### 説明変数",
        "## 考えられる施策",
        "### 転入率",
        "### 転出率",
        "### 出生率",
        "### 死亡率",
        "### 人口増減率",
        "### 社会増減率",
        "### 自然増減率",
    ),
))


def _format_percent(value: object) -> str:
    if value is None:
        return "-"
    return f"{float(value) * 100:.2f}%"


def _compose_target_section(target_overview: dict | None, catalog: VariablePremiseCatalog) -> list[str]:
    # The frontend sends only z-scores and other tabs' prose, so without these lines the model
    # guessed the measured values and their sign from that prose (Issue #148).
    metrics = (target_overview or {}).get("metrics", [])
    if not metrics:
        return []
    region_count = target_overview.get("region_count")
    scope = f"読み込みデータに含まれる{region_count}地域" if region_count else "読み込みデータに含まれる地域"
    lines = [
        f"【目的変数の実測値（平均・偏差値・順位は{scope}の中での値。平均は単純平均）】",
        "「### 目的変数」の実測値と水準は、この節の値と評価だけを根拠に述べること。符号の意味が書かれた指標は、そのとおりに述べること。",
    ]
    for metric in metrics:
        name = metric["metric"]
        value = metric.get("selected_value")
        value_text = f"値={_format_percent(value)}"
        sign = catalog.describe_sign(name, value)
        if sign:
            value_text += f"（{sign}）"
        parts = [f"・{name}: {value_text}", f"平均={_format_percent(metric.get('mean'))}"]
        if metric.get("deviation_score") is not None:
            parts.append(f"偏差値={metric['deviation_score']:.1f}")
        if metric.get("rank") is not None and metric.get("valid_region_count"):
            parts.append(f"順位={metric['rank']}/{metric['valid_region_count']}（値の大きい順）")
        parts.append(f"評価={catalog.describe_level(name, value, metric.get('mean'))}")
        lines.append(" ".join(parts))
    return [*lines, ""]


def generate_summary(api_key: str, overview_text: str, twodmap_text: str, region: str, contribution_summary: str = "", z_score_summary: str = "", contribution_explanation: str = "", model: str = OPENAI_MODEL, variable_columns: Sequence[str] = (), target_overview: dict | None = None) -> str:
    if not api_key:
        raise ValueError("有効なAPIキーが必要です。")

    catalog = load_variable_premises()
    lines = [f"対象地域: {region}", "", *_compose_target_section(target_overview, catalog)]

    if z_score_summary:
        lines += [
            "【特徴量の可視化：各変数の標準化値（0が全体平均、正が平均超、負が平均未満）】",
            "標準化値が大きい（正）→ その地域でその変数が全体平均より高い",
            "標準化値が小さい（負）→ その地域でその変数が全体平均より低い",
            z_score_summary,
            "",
        ]
    if contribution_summary:
        lines += [
            "【重回帰分析：説明変数の偏回帰係数（符号と大きさが重要）】",
            "正の値 → その変数が増えると人口増減率が上昇する方向に寄与",
            "負の値 → その変数が増えると人口増減率が低下する方向に寄与",
            "標準化値と偏回帰係数の符号を組み合わせることで、各変数が対象地域の人口動態に与える実質的な影響を判断すること。",
            contribution_summary,
            "",
        ]
    if contribution_explanation:
        lines += ["【インパクト分析のAI解説（転入率・転出率・出生率・死亡率・社会増減率・自然増減率・人口増減率の偏回帰係数まとめ）】", contribution_explanation, ""]
    if overview_text:
        lines += ["【現状把握のAI解説】", overview_text, ""]
    if twodmap_text:
        lines += ["【4象限分析のAI解説】", twodmap_text, ""]

    lines.append(
        "以上の分析内容をもとに、「## 分析から読み取れること」（### 目的変数 / ### 説明変数）と"
        "「## 考えられる施策」（### 転入率 / ### 転出率 / ### 出生率 / ### 死亡率 / ### 人口増減率 / ### 社会増減率 / ### 自然増減率）の"
        "構成で整理してください。施策は各小見出しに3項目以上、各施策に具体的な実現方法を記述してください。"
    )

    # The inputs are free text assembled by the frontend, so variables are found by name in it.
    # The closing instruction names all seven targets, so their premises are always included.
    names = list_mentioned_variable_names("\n".join(lines), variable_columns, catalog)
    section = compose_premise_section(names, catalog)
    if section:
        lines[-1:-1] = [section, ""]

    user_prompt = "\n".join(lines)

    return chat_completion(
        api_key=api_key,
        model=model,
        prompt=PROMPT,
        user_prompt=user_prompt,
    )
