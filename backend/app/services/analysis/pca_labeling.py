"""
PCA 主成分ラベルを OpenAI API で自動命名するモジュール。

- モデルは gpt-4o-mini 固定（フロントから指定させない）
- API キーはリクエスト毎に受け取り、env / ログ / ディスクには一切保存しない
"""
from __future__ import annotations

import json
import re
from typing import Any

from app.services.llm import (
    LLMErrorKind,
    LLMServiceError,
    PromptContract,
    chat_completion,
    register_prompt,
)
from app.services.variable_premises import (
    DesirableDirection,
    VariablePremiseCatalog,
    compose_premise_section,
    load_variable_premises,
)

OPENAI_MODEL = "gpt-4o-mini"
MAX_TOKENS = 300

SYSTEM_PROMPT = (
    "あなたは地域統計に詳しいデータサイエンティストです。"
    "主成分の代表的な説明変数と符号を与えるので、"
    "各主成分を 15 文字以内の日本語ラベル（名詞句）で命名してください。"
    "各ラベルは互いに重複・類似してはいけません。同じ単語や類義語が"
    "2つ以上の主成分で使われることを避けてください。"
    "似た特徴を含む主成分でも、「どこが違うか」に着目して命名してください。"
    "正側 vs 負側の対比軸として命名してください。"
    "変数の意味は、ユーザーが渡す『分析の前提』の定義に従って解釈してください。"
    "望ましい向きが逆の変数が同じ側に並ぶ主成分では、『良好』『充実』『悪化』のような良し悪しを含む語を避け、"
    "変数の内容を表す語で命名してください。"
    "出力は JSON で {\"PC1\": \"...\", \"PC2\": \"...\"} の形にしてください。"
)

PROMPT = register_prompt(PromptContract(
    name="analysis.pca.labels.v1",
    system_prompt=SYSTEM_PROMPT,
    max_tokens=MAX_TOKENS,
    temperature=0.2,
    response_format={"type": "json_object"},
))


def _strip_code_fences(text: str) -> str:
    """OpenAI が ```json ... ``` で囲って返してきた場合にコードフェンスを剥がす。"""
    stripped = text.strip()
    # ```json\n ... \n``` または ```\n ... \n``` の両方に対応
    match = re.match(r"^```(?:json)?\s*\n?(.*?)\n?```$", stripped, re.DOTALL)
    if match:
        return match.group(1).strip()
    return stripped

_MIXED_DESIRABILITY_NOTE = (
    "  （注: この主成分は、望ましい向きが逆の変数が同じ側に並ぶ。『充実』『良好』『悪化』のような"
    "良し悪しを含む語を避け、変数の内容を表す語で命名すること）"
)


def _compose_denominator_effect_note(variable_names: list[str]) -> str:
    return (
        f"  （注: 分母効果のある変数（{'、'.join(variable_names)}）が含まれる。人口が少ない地域ほど高く出るため、"
        "この主成分を『充実』と読まず、人口規模の小ささを表す可能性も踏まえて命名すること）"
    )


def _has_mixed_desirability(top_pairs: list[tuple[str, float]], catalog: VariablePremiseCatalog) -> bool:
    # A side of the axis is "desirable" when loading sign and desirable direction agree.
    # gpt-4o-mini named such mixed components 「医療福祉の充実」 when left to judge this itself.
    sides = set()
    for name, loading in top_pairs:
        direction = catalog.resolve_direction(name)
        if direction is DesirableDirection.UNDETERMINED or loading == 0:
            continue
        sides.add((loading > 0) == (direction is DesirableDirection.HIGHER_IS_BETTER))
    return len(sides) > 1


def _build_user_prompt(
        components: list[list[float]],
        feature_columns: list[str],
        top_k: int,
) -> str:
    lines: list[str] = [
        "以下は主成分分析の各主成分における、代表的な説明変数（|loading| 上位）と符号付き loading 値です。",
        "各主成分の意味を表す 15 文字以内の日本語ラベルを付けてください。",
        "",
    ]

    catalog = load_variable_premises()
    top_variable_names: list[str] = []
    for i, comp in enumerate(components, start=1):
        pairs = list(zip(feature_columns, comp))
        pairs.sort(key=lambda x: abs(x[1]), reverse=True)
        top_pairs = pairs[:top_k]
        lines.append(f"■ PC{i}")
        for name, loading in top_pairs:
            sign = "+" if loading >= 0 else "-"
            lines.append(f"  {sign} {name} ({loading:+.3f})")
            top_variable_names.append(name)
        if _has_mixed_desirability(top_pairs, catalog):
            lines.append(_MIXED_DESIRABILITY_NOTE)
        denominator_effect_names = [name for name, _ in top_pairs if catalog.has_denominator_effect(name)]
        if denominator_effect_names:
            lines.append(_compose_denominator_effect_note(denominator_effect_names))
        lines.append("")
    section = compose_premise_section(top_variable_names, catalog)
    if section:
        lines += [section, ""]
    lines.append(
        f'出力は必ず JSON オブジェクト形式で、キーは "PC1" から "PC{len(components)}" までを含めてください。'
    )
    
    
    return "\n".join(lines)

def generate_pc_labels(
        api_key: str,
        components: list[list[float]],
        feature_columns: list[str],
        top_k: int = 8,
        model: str | None = None,
) -> dict[str, str]:
    
    if not api_key or not isinstance(api_key, str):
        raise ValueError("APIキーが提供されていません。")
    if not components:
        raise ValueError("主成分の情報が提供されていません。")
    if not feature_columns:
        raise ValueError("特徴量が提供されていません。")
    if any(len(row) != len(feature_columns) for row in components):
        raise ValueError("主成分の次元数と特徴量の数が一致しません。")

    user_prompt = _build_user_prompt(components, feature_columns, top_k)

    try:
        content = chat_completion(
            api_key=api_key,
            model=model or OPENAI_MODEL,
            prompt=PROMPT,
            user_prompt=user_prompt,
        )
    except LLMServiceError as exc:
        if exc.kind == LLMErrorKind.EMPTY_RESPONSE:
            raise ValueError("APIの応答が空でした。") from exc
        raise ValueError("OpenAI APIとの通信に失敗しました。APIキーやネットワーク接続を確認してください。")
    except Exception:
        raise ValueError("予期せぬエラーが発生しました。")

    content = _strip_code_fences(content)

    try:
        parsed: Any = json.loads(content)
    except json.JSONDecodeError:
        raise ValueError("APIの応答がJSON形式ではありませんでした。応答内容: " + content)

    if not isinstance(parsed, dict):
        raise ValueError("APIの応答がJSONオブジェクトではありません。")

    labels: dict[str, str] = {}
    for i in range(1, len(components) + 1):
        key = f"PC{i}"
        if key not in parsed:
            raise ValueError(f"APIの応答に{key}が含まれていませんでした。応答内容: " + content)
        value = parsed.get(key)
        if not isinstance(value, str) or not value.strip():
            raise ValueError(f"{key} のラベルが応答に含まれていません。再実行してください。")
        # 15 文字指示はモデルへのお願いなので、超えても切り詰めて受け入れる
        labels[key] = value.strip()[:15]

    return labels
