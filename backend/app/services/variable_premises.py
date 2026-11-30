"""Variable definitions and desirable directions read from knowledge Markdown."""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass
from enum import Enum
from functools import lru_cache
import math
import os
import sys
import unicodedata

from app.services.chatbot.indexing import split_markdown_sections

PREMISES_FILE_NAME = "06_変数の定義と望ましい向き.md"
_VARIABLE_HEADING_LEVEL = 2
_ALIAS_SEPARATOR = ", "


class DesirableDirection(str, Enum):
    HIGHER_IS_BETTER = "大きいほど望ましい"
    LOWER_IS_BETTER = "小さいほど望ましい"
    UNDETERMINED = "一概に言えない"


class Desirability(str, Enum):
    DESIRABLE = "望ましい側"
    UNDESIRABLE = "望ましくない側"
    NOT_JUDGED = "良し悪しは判断しない"


_DIRECTION_SIGNS = {
    DesirableDirection.HIGHER_IS_BETTER: 1,
    DesirableDirection.LOWER_IS_BETTER: -1,
    DesirableDirection.UNDETERMINED: 0,
}


def _to_finite_float(value: object) -> float | None:
    try:
        number = float(value)  # type: ignore[arg-type]
    except (TypeError, ValueError):
        return None
    return number if math.isfinite(number) else None


def assess_against_reference(
    direction: DesirableDirection, value: object, reference: object
) -> Desirability:
    value_number = _to_finite_float(value)
    reference_number = _to_finite_float(reference)
    if value_number is None or reference_number is None:
        return Desirability.NOT_JUDGED
    signed_difference = _DIRECTION_SIGNS[direction] * (value_number - reference_number)
    if signed_difference > 0:
        return Desirability.DESIRABLE
    if signed_difference < 0:
        return Desirability.UNDESIRABLE
    return Desirability.NOT_JUDGED


@dataclass(frozen=True)
class VariablePremise:
    column_name: str
    aliases: tuple[str, ...]
    definition: str
    desirable_direction: DesirableDirection
    caution: str | None
    has_denominator_effect: bool = False
    positive_meaning: str | None = None
    negative_meaning: str | None = None


_FIELD_NAMES = ("別名", "定義", "望ましい向き", "分母効果", "解釈上の注意", "プラスの意味", "マイナスの意味")


def _to_lookup_key(variable_name: str) -> str:
    # NFKC folds the full-width spellings the source workbooks mix in (～, １, ％).
    return unicodedata.normalize("NFKC", variable_name).strip()


class VariablePremiseCatalog:
    def __init__(self, premises: Iterable[VariablePremise]) -> None:
        self._premises_by_key: dict[str, VariablePremise] = {}
        for premise in premises:
            for name in (premise.column_name, *premise.aliases):
                key = _to_lookup_key(name)
                if key in self._premises_by_key:
                    raise ValueError(f"変数名「{name}」が複数の前提に書かれています。")
                self._premises_by_key[key] = premise

    def find(self, variable_name: str) -> VariablePremise | None:
        return self._premises_by_key.get(_to_lookup_key(variable_name))

    def resolve_direction(self, variable_name: str) -> DesirableDirection:
        # A variable the premises do not define must not be judged good or bad (ADR 0003).
        premise = self.find(variable_name)
        return premise.desirable_direction if premise else DesirableDirection.UNDETERMINED

    def list_mentioned_in(self, text: str) -> list[VariablePremise]:
        # Plain substring match, no word boundaries: "転出率" also matches inside "全年代転出率",
        # which only adds one harmless extra premise to the prompt.
        normalized_text = _to_lookup_key(text)
        mentioned: dict[str, VariablePremise] = {}
        for key, premise in self._premises_by_key.items():
            if key in normalized_text:
                mentioned.setdefault(premise.column_name, premise)
        return list(mentioned.values())

    def has_denominator_effect(self, variable_name: str) -> bool:
        premise = self.find(variable_name)
        return premise is not None and premise.has_denominator_effect

    def describe_level(self, variable_name: str, value: object, reference: object) -> str:
        # The desirable direction stays for contribution checks; only the level is withheld,
        # because a small population alone makes per-capita facility counts high (Issue #139).
        if self.has_denominator_effect(variable_name):
            return "良し悪しは判断しない（分母効果）"
        return assess_against_reference(self.resolve_direction(variable_name), value, reference).value

    def describe_sign(self, variable_name: str, value: object) -> str | None:
        # The definition alone did not stop gpt-4o-mini from reading -0.55% as births exceeding
        # deaths, so the meaning of the sign itself is spelled out (Issue #148).
        premise = self.find(variable_name)
        number = _to_finite_float(value)
        if premise is None or premise.positive_meaning is None or number is None or number == 0:
            return None
        return f"プラス: {premise.positive_meaning}" if number > 0 else f"マイナス: {premise.negative_meaning}"

    def is_contribution_against_direction(
        self, target_name: str, feature_name: str, coefficient: float
    ) -> bool:
        # True when moving the feature toward its desirable direction is estimated to
        # move the target away from its own. NaN compares False, so it is never flagged.
        target_sign = _DIRECTION_SIGNS[self.resolve_direction(target_name)]
        feature_sign = _DIRECTION_SIGNS[self.resolve_direction(feature_name)]
        return target_sign * feature_sign * coefficient < 0


def _parse_fields(column_name: str, body: str) -> dict[str, str]:
    fields: dict[str, str] = {}
    for line in body.splitlines():
        if not line.strip():
            continue
        name, separator, value = line.removeprefix("- ").partition(": ")
        if not line.startswith("- ") or not separator or name not in _FIELD_NAMES:
            raise ValueError(f"「{column_name}」の前提に読めない行があります: {line}")
        if name in fields:
            raise ValueError(f"「{column_name}」の前提に「{name}」が2回書かれています。")
        fields[name] = value.strip()
    return fields


def _parse_premise(column_name: str, body: str) -> VariablePremise:
    fields = _parse_fields(column_name, body)
    for required in ("定義", "望ましい向き"):
        if not fields.get(required):
            raise ValueError(f"「{column_name}」の前提に「{required}」がありません。")
    try:
        direction = DesirableDirection(fields["望ましい向き"])
    except ValueError:
        raise ValueError(
            f"「{column_name}」の望ましい向き「{fields['望ましい向き']}」は使えません。"
        ) from None
    denominator_effect = fields.get("分母効果")
    if denominator_effect not in (None, "あり"):
        raise ValueError(
            f"「{column_name}」の分母効果「{denominator_effect}」は使えません。「あり」だけを書きます。"
        )
    positive_meaning = fields.get("プラスの意味")
    negative_meaning = fields.get("マイナスの意味")
    if (positive_meaning is None) != (negative_meaning is None):
        # With only one side written, the other sign would be left for the model to guess.
        raise ValueError(f"「{column_name}」の前提には「プラスの意味」と「マイナスの意味」を両方書きます。")
    aliases = tuple(alias.strip() for alias in fields["別名"].split(_ALIAS_SEPARATOR)) if fields.get("別名") else ()
    if not all(aliases):
        raise ValueError(f"「{column_name}」の別名に空の名前があります。")
    return VariablePremise(
        column_name=column_name,
        aliases=aliases,
        definition=fields["定義"],
        desirable_direction=direction,
        caution=fields.get("解釈上の注意"),
        has_denominator_effect=denominator_effect == "あり",
        positive_meaning=positive_meaning,
        negative_meaning=negative_meaning,
    )


def parse_variable_premises(markdown: str) -> VariablePremiseCatalog:
    premises: list[VariablePremise] = []
    for section in split_markdown_sections(markdown):
        if section.heading_level is None or section.heading_level < _VARIABLE_HEADING_LEVEL:
            continue
        if section.heading_level > _VARIABLE_HEADING_LEVEL:
            # A sub-heading would silently cut the variable's fields out of its section.
            raise ValueError(f"変数の前提に小見出し「{section.heading}」は使えません。")
        premises.append(_parse_premise(section.heading, section.body))
    return VariablePremiseCatalog(premises)


def _knowledge_dir() -> str:
    if getattr(sys, "frozen", False):
        return os.path.join(sys._MEIPASS, "knowledge")
    return os.path.join(os.path.dirname(__file__), "..", "..", "knowledge")


@lru_cache(maxsize=1)
def load_variable_premises() -> VariablePremiseCatalog:
    with open(os.path.join(_knowledge_dir(), PREMISES_FILE_NAME), encoding="utf-8") as file:
        return parse_variable_premises(file.read())


DENOMINATOR_EFFECT_NOTE = (
    "施設などの数を人口で割った値なので、施設が増えていなくても、人口が少ない・減っている地域ほど高く出る（分母効果）。"
    "平均より高いことを施設や交通の充実と読まず、水準の良し悪しを判断しない。"
    "人口が減ると値が上がるので、人口増減との関連（係数・寄与）には逆因果や疑似相関が含まれうる。"
)

PREMISE_READING_RULES = (
    "- 望ましい向きは、住民の暮らしにとって値が大きいほど望ましいか、小さいほど望ましいかを表す。"
    "偏差値・順位・寄与の大小とは別の概念であり、順位が高い（値が大きい）ことは望ましいことを意味しない。\n"
    "- 望ましい向きが「一概に言えない」変数と、この前提に載っていない変数は、良し悪しを推測せず、値の大小だけを述べる。\n"
    "- 寄与の向きが望ましい向きと食い違う変数は、評価は寄与で行い、食い違いを注意として併記し、"
    "疑似相関や逆因果の可能性に触れる。望ましくない向きへ変数を動かす施策は提案しない。\n"
    "- 分母効果のある変数は、平均より高い（偏差値・順位が高い）ことを充実と読まず、水準の良し悪しを判断しない。"
    "寄与との食い違いの判定には望ましい向きを使う。\n"
    "- 増減率は、プラスが増加、マイナスが減少を表す。符号の意味が書かれた変数は、その意味のとおりに述べ、逆の意味で書かない。"
)

_UNDEFINED_PREMISE_NOTE = "一概に言えない（分析の前提に定義がない変数。良し悪しを推測しない）"


def _format_premise_line(premise: VariablePremise) -> str:
    parts = [
        f"望ましい向き: {premise.desirable_direction.value}",
        f"定義: {premise.definition}",
    ]
    if premise.positive_meaning:
        parts.append(f"符号の意味: プラスは{premise.positive_meaning}、マイナスは{premise.negative_meaning}")
    if premise.has_denominator_effect:
        parts.append(f"分母効果: {DENOMINATOR_EFFECT_NOTE}")
    if premise.caution:
        parts.append(f"解釈上の注意: {premise.caution}")
    return f"・{premise.column_name} — " + "／".join(parts)


def compose_premise_section(
    variable_names: Iterable[str], catalog: VariablePremiseCatalog | None = None
) -> str:
    active_catalog = catalog or load_variable_premises()
    lines: list[str] = []
    listed_column_names: set[str] = set()
    for name in dict.fromkeys(variable_names):
        premise = active_catalog.find(name)
        if premise is None:
            lines.append(f"・{name} — 望ましい向き: {_UNDEFINED_PREMISE_NOTE}")
        elif premise.column_name not in listed_column_names:
            listed_column_names.add(premise.column_name)
            lines.append(_format_premise_line(premise))
    if not lines:
        return ""
    return "\n".join(["■ 分析の前提（変数の定義と望ましい向き）", PREMISE_READING_RULES, *lines])


def list_mentioned_variable_names(
    text: str,
    column_names: Iterable[str] = (),
    catalog: VariablePremiseCatalog | None = None,
) -> list[str]:
    active_catalog = catalog or load_variable_premises()
    names = [premise.column_name for premise in active_catalog.list_mentioned_in(text)]
    normalized_text = _to_lookup_key(text)
    for column_name in column_names:
        key = _to_lookup_key(str(column_name))
        if key and key in normalized_text and active_catalog.find(column_name) is None:
            names.append(str(column_name))
    return list(dict.fromkeys(names))
