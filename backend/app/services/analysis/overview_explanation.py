"""
PCA 主成分ラベルを OpenAI API で自動命名するモジュール。

- モデルは gpt-4o-mini 固定（フロントから指定させない）
- API キーはリクエスト毎に受け取り、env / ログ / ディスクには一切保存しない
"""
from __future__ import annotations

import re
from typing import Any

from app.services.llm import PromptContract, chat_completion, register_prompt
from app.services.variable_premises import (
    VariablePremiseCatalog,
    compose_premise_section,
    load_variable_premises,
)

OPENAI_MODEL = "gpt-4o-mini"
MAX_TOKENS = 800

SYSTEM_PROMPT = (
    "あなたは地域統計に詳しいデータアナリストです。"
    "与えられた地域のOverview指標データを基に、"
    "その地域の特徴を簡潔かつ分かりやすい日本語で解説してください。"
    "出力はMarkdown形式で、300〜500字程度。"
    "『強み』『課題』『特徴的な傾向』の3観点で箇条書きにまとめてください。"
    "『強み』『課題』は、ユーザーが渡す『分析の前提』の望ましい向きと、各行の『評価』（望ましい側／望ましくない側）に従って分類してください。"
    "順位や偏差値が高いことを、それだけで強みと読まないでください。"
    "望ましい向きが『一概に言えない』変数は、強み・課題に入れず『特徴的な傾向』で値の大小だけを述べてください。"
    "『評価』が『良し悪しは判断しない（分母効果）』の変数は、強み・課題に入れず、"
    "『特徴的な傾向』で人口規模の影響を受けた値であることを添えて述べてください。"
    "その変数について『充実』『便利』『多い』のような水準を良く言う語は、打ち消す前提でも使わないでください。"
    "平均・順位・偏差値・Z-scoreは、ユーザーが渡す読み込みデータに含まれる地域の中で計算した値です。"
    "読み込みデータの外（全国・他の都道府県・県全体の値など）との比較として書かないでください。"
    "あなたが持っている外部の知識による比較や数値も加えないでください。"
    "平均は読み込みデータに含まれる地域の単純平均です。『県平均』『全国平均』と呼ばないでください。"
    "解説の冒頭（最初の見出しの前）に、『比較の範囲：読み込みデータに含まれるN地域』の1行を、見出し記号を付けずにこの表記のまま書いてください。"
    "Nには、ユーザーが渡す地域の数を使ってください。"
    "本文でも、比較の範囲を地名や『県』『全国』などの言葉で言い換えないでください。"
)

PROMPT = register_prompt(PromptContract(
    name="analysis.overview.v1",
    system_prompt=SYSTEM_PROMPT,
    max_tokens=MAX_TOKENS,
    temperature=0.3,
    required_headings=("強み", "課題", "特徴的な傾向"),
))


def _strip_code_fences(text: str) -> str:
    """OpenAI が ```json ... ``` で囲って返してきた場合にコードフェンスを剥がす。"""
    stripped = text.strip()
    # ```json\n ... \n``` または ```\n ... \n``` の両方に対応
    match = re.match(r"^```(?:json)?\s*\n?(.*?)\n?```$", stripped, re.DOTALL)
    if match:
        return match.group(1).strip()
    return stripped

_DENOMINATOR_EFFECT_HINT = " ※人口が少ないため高く出ている値。施設や交通が多い・充実している・便利だとは書かない"


def _denominator_effect_hint(catalog: VariablePremiseCatalog, variable_name: str) -> str:
    # gpt-4o-mini wrote 「交通インフラは充実」 for 大子町 in 2 of 3 runs with the system rule alone,
    # so the wording rule is placed on the data line itself (manual check, Issue #139).
    return _DENOMINATOR_EFFECT_HINT if catalog.has_denominator_effect(variable_name) else ""


def _describe_comparison_scope(region_count: int | None) -> str:
    if region_count is None:
        return "読み込みデータに含まれる地域"
    return f"読み込みデータに含まれる{region_count}地域"


def _format_valid_count_when_fewer(valid_region_count: int | None, region_count: int | None) -> str | None:
    # 欠損のない指標にまで (n=…) を付けると全行に同じ数が並び、見出しの N と区別できなくなるので、減ったときだけ付ける。
    if valid_region_count is None or region_count is None or valid_region_count >= region_count:
        return None
    return f"(n={valid_region_count})"


def _describe_cause_scope(target_region_count: int | None, explanatory_region_count: int | None) -> str:
    if target_region_count == explanatory_region_count:
        scope = _describe_comparison_scope(target_region_count)
        return f"※平均とZ-scoreは、{scope}の中での値（平均は単純平均）。"
    return (
        "※平均とZ-scoreは、目的変数（人口関係データ）は"
        f"{_describe_comparison_scope(target_region_count)}、説明変数（想定される原因）は"
        f"{_describe_comparison_scope(explanatory_region_count)}の中での値（平均は単純平均）。"
    )


def _build_user_prompt(
        region_overview: dict,
        causes: dict | None = None,
        migration: dict | None = None,
) -> str:
    
    """
    Overview の各種データを LLM 向けテキストに整形する。

    - region_overview: build_region_overview() の返り値（必須）
      region_count を比較範囲の地域数に、各指標の valid_region_count を順位の分母に使う
    - causes: build_cause_features() の返り値（任意、あれば z-score 上位を付与）
      target_region_count / explanatory_region_count を比較範囲の地域数に、各特徴量の valid_region_count を欠損時の件数に使う
    - migration: build_migration_overview() の返り値（任意、あれば転出率を付与）
    """
    
    selected = region_overview.get("selected_region", "(不明)")
    compare = region_overview.get("compare_region")
    region_count = region_overview.get("region_count")
    comparison_scope = _describe_comparison_scope(region_count)
    metrics = region_overview.get("metrics", [])
    catalog = load_variable_premises()
    mentioned_names: list[str] = []

    lines: list[str] = [
        f"対象地域: {selected}",
    ]
    if compare:
        lines.append(f"比較地域: {compare}")
    lines.append("")
    lines.append("■ 主要指標一覧（選択地域の値／平均／平均との差／順位（値の大きい順。1位が最大）／偏差値／平均と比べた良し悪し）")
    lines.append(
        f"※平均・順位・偏差値は、{comparison_scope}の中での値。"
        f"平均は{comparison_scope}の単純平均で、県全体の値や全国の値ではない。"
        "順位=k/mは、その指標を計算できたm地域の中でk位。"
        "(n=…)が付いた指標は、欠損のためn地域だけで計算した値。"
    )

    # デーブル形式で指標を列挙
    for m in metrics:
        name = m.get("metric", "")
        sv = m.get("selected_value")
        mean = m.get("mean")
        diff = m.get("diff_from_mean")
        rank = m.get("rank")
        dev = m.get("deviation_score")
        valid_region_count = m.get("valid_region_count")

        parts = [f"・{name}:"]
        valid_count_token = _format_valid_count_when_fewer(valid_region_count, region_count)
        if valid_count_token:
            parts.append(valid_count_token)
        parts.append(f"値={_fmt_pct(sv)}")
        parts.append(f"平均={_fmt_pct(mean)}")
        parts.append(f"平均との差={_fmt_pct(diff)}")
        if rank is not None:
            parts.append(f"順位={rank}/{valid_region_count}" if valid_region_count is not None else f"順位={rank}")
        if dev is not None:
            parts.append(f"偏差値={dev:.2f}")
        parts.append(f"評価={catalog.describe_level(name, sv, mean)}{_denominator_effect_hint(catalog, name)}")
        lines.append(" ".join(parts))
        mentioned_names.append(name)

    if compare:
        lines.append("")
        lines.append(f"■ {compare}との比較")
        for m in metrics:
            diff_vs = m.get("diff_vs_compare")
            if diff_vs is None:
                continue
            lines.append(f"・{m['metric']}: {_fmt_pct(diff_vs, signed=True)}")
    
    if causes:
        features = causes.get("features", [])[:8]
        if features:
            target_region_count = causes.get("target_region_count")
            explanatory_region_count = causes.get("explanatory_region_count")
            lines.append("")
            lines.append("■ 平均から特徴的に乖離している指標（|Z-score| 上位）")
            lines.append(_describe_cause_scope(target_region_count, explanatory_region_count))
            for f in features:
                n = f.get("name", "")
                z = f.get("z_score", 0.0)
                raw = f.get("raw_value")
                mean_v = f.get("mean")
                vtype = f.get("value_type", "")
                tag = "[目的]" if vtype == "target" else "[説明]"
                sheet_region_count = (
                    target_region_count if f.get("variable_type") == "target" else explanatory_region_count
                )
                valid_count_token = _format_valid_count_when_fewer(f.get("valid_region_count"), sheet_region_count)
                count_part = f"{valid_count_token} " if valid_count_token else ""
                lines.append(
                    f"・{tag} {n}: {count_part}Z={z:.2f} (値={raw}, 平均={mean_v}) "
                    f"評価={catalog.describe_level(n, raw, mean_v)}{_denominator_effect_hint(catalog, n)}"
                )
                mentioned_names.append(n)
                
    if migration:
        s = migration["selected"]
        migration_region_count = s.get("total_count")
        lines.append("")
        lines.append("■ 県外転出状況")
        lines.append(f"※順位は、{_describe_comparison_scope(migration_region_count)}の中での順位。")
        if s.get("total_migration_rate") is not None:
            lines.append(f"・全年代転出率：{_fmt_pct(s['total_migration_rate'])}")
            mentioned_names.append("全年代転出率")
        if s.get("young_migration_rate") is not None:
            lines.append(f"・15~39才転出率：{_fmt_pct(s['young_migration_rate'])}")
            mentioned_names.append("15~39才転出率")
        if s.get("total_rank") is not None:
            lines.append(f"・全年代転出率順位：{s['total_rank']} / {s.get('total_count', '?')}")
        
    
    section = compose_premise_section(mentioned_names, catalog)
    if section:
        lines += ["", section]

    lines.append("")
    lines.append(
        "以上の情報をもとに、対象地域の特徴を『強み』『課題』『特徴的な傾向』の3観点で300〜500字程度のMarkdown形式で解説してください。"
        f"解説の冒頭（最初の見出しの前）に『比較の範囲：{comparison_scope}』の1行を、見出し記号を付けずにこの表記のまま書いてください。"
    )
    return "\n".join(lines)

def _fmt_pct(value: Any, signed: bool = False) -> str:
    """数値をパーセント表記に整形する。signed=True なら符号も付与する。"""
    if value is None:
        return "-"
    try:
        pct = float(value) * 100
        if signed:
            sign = "+" if pct >= 0 else "-"
            return f"{sign}{abs(pct):.2f}%"
        else:
            return f"{pct:.2f}%"
    except (TypeError, ValueError):
        return str(value)

def generate_overview_explanation(
        api_key: str,
        region_overview: dict,
        causes: dict | None = None,
        migration: dict | None = None,
        model: str | None = None,
) -> str:

    if not api_key or not isinstance(api_key, str):
        raise ValueError("APIキーが提供されていません。")
    if not region_overview:
        raise ValueError("地域の概要データが提供されていません。")
    if not region_overview.get("metrics"):
        raise ValueError("指標データが空です。先にOverviewデータを取得してください。")
    

    
    user_prompt = _build_user_prompt(region_overview, causes, migration)

    return chat_completion(
        api_key=api_key,
        model=model or OPENAI_MODEL,
        prompt=PROMPT,
        user_prompt=user_prompt,
    )
    
