"""Strict claim schema and claim-by-claim grounding validation."""

from __future__ import annotations

import math
import re
from collections.abc import Mapping
from dataclasses import dataclass
from numbers import Real
from typing import Any

from pydantic import BaseModel, ConfigDict, Field, StrictStr, field_validator

from app.services.chatbot.planner.capabilities import SUMMARY_POLICY_LIMITATION
from app.services.chatbot.planner.facts import CapabilityFact, CapabilityFactPack


STALE_CONTEXT_FALLBACK = (
    "分析結果が更新されたため、この回答は表示できません。もう一度質問してください。"
)
UNGROUNDED_ANSWER_FALLBACK = (
    "根拠を確認できる回答を生成できませんでした。質問を具体的にして、もう一度お試しください。"
)
PARTIAL_ANSWER_WARNING = "一部の記述は根拠を確認できなかったため除外しました。"
_NUMBER_RE = re.compile(
    r"(?<![A-Za-z\d.])([+\-\u2212]?\d[\d,]*(?:\.\d+)?)(\s*%)?(?![A-Za-z\d.])"
)
_REGION_RE = re.compile(
    r"(?:^|[\s　「『（(、,:：])"
    r"([一-龥ぁ-んァ-ヶー]{1,12}(?:都|道|府|県|市|区|町|村))"
    r"(?=$|[\s　のはがをでもとへに、。,.」』）)])"
)
_NAMED_REGION_RE = re.compile(
    r"(?:対象|地域|自治体)(?:は|が|=|:|：)\s*"
    r"[「『]?([一-龥ぁ-んァ-ヶー]{1,12}(?:都|道|府|県|市|区|町|村))"
)
_COMPONENT_RE = re.compile(
    r"(?i)(?:(?<![A-Za-z0-9])PC\s*(\d+)(?!\d)|第\s*(\d+)\s*主成分)"
)
_RANK_RE = re.compile(r"第\s*(\d+)\s*位|(?<!\d)(\d+)\s*位")
_IMPACT_RELATION_RE = re.compile(
    r"([^\s、。,.]+?)に対する([^\s、。,.]+?)の係数"
)
_QUADRANT_RE = re.compile(
    r"(強み×機会|弱み×機会|弱み×脅威|強み×脅威|[①②③④]?(?:右上|左上|左下|右下))"
)
_TWODMAP_FEATURE_RE = re.compile(
    r"(?:^|[\s　、。,.])([^\s　、。,.]{1,50}?)(?:は|が)"
    r".{0,24}?(?:強み×機会|弱み×機会|弱み×脅威|強み×脅威|[①②③④]?(?:右上|左上|左下|右下))"
)
_TWODMAP_REGION_TOPIC_FEATURE_RE = re.compile(
    r"[一-龥ぁ-んァ-ヶー]{1,12}(?:都|道|府|県|市|区|町|村)"
    r"(?:では|において|の)\s*([^\s　、。,.]{1,50}?)(?:は|が)"
    r".{0,24}?(?:強み×機会|弱み×機会|弱み×脅威|強み×脅威|[①②③④]?(?:右上|左上|左下|右下))"
)
_TWODMAP_TARGET_RE = re.compile(r"(人口増減率|社会増減率|自然増減率)")
_TWODMAP_AXIS_VALUE_RE = re.compile(
    r"(?P<axis>横軸|縦軸|[xXｘＸ]軸|[yYｙＹ]軸)"
    r"(?:の(?:値|座標))?(?:は|が|=|:|：)?\s*"
    r"(?P<value>[+\-\u2212]?\d[\d,]*(?:\.\d+)?)"
    r"(?P<context>[^、。,\n;；]{0,120})"
)
_SIMULATION_VALUE_RE = re.compile(
    r"(?P<label>変更前(?:予測値)?|変更前の予測値|実測値|変更後(?:試算値)?|変更後の試算値|"
    r"予測変化量|試算変化量|変化量)"
    r"(?:は|が|=|:|：)?\s*"
    r"(?P<value>[+\-\u2212]?\d[\d,]*(?:\.\d+)?)"
    r"(?P<context>[^、。,\n;；]{0,120})"
)
_QUADRANT_ALIASES = {
    "右上": "強み×機会",
    "①右上": "強み×機会",
    "左上": "弱み×機会",
    "②左上": "弱み×機会",
    "左下": "弱み×脅威",
    "③左下": "弱み×脅威",
    "右下": "強み×脅威",
    "④右下": "強み×脅威",
}
_EXPLICIT_FIELD_PATTERNS: Mapping[str, tuple[re.Pattern[str], ...]] = {
    "target": (
        re.compile(
            r"目的変数(?:は|が|=|:|：)\s*[「『]?"
            r"([^\s、。,.「」『』]+?)(?=です|である|となる|の|が|は|を|へ|に|と|で|、|。|$)"
        ),
    ),
    "feature": (
        re.compile(
            r"(?<!目的)(?:特徴量|説明変数|変数|項目|最上位)(?:の|は|が|=|:|：)\s*[「『]?"
            r"([^\s、。,.「」『』]+?)(?=です|である|となる|の|が|は|を|へ|に|と|で|、|。|$)"
        ),
    ),
}


class StructuredClaim(BaseModel):
    """One independently removable answer claim with explicit evidence IDs."""

    model_config = ConfigDict(frozen=True, extra="forbid", str_strip_whitespace=True)

    text: StrictStr = Field(min_length=1, max_length=1_000)
    fact_ids: tuple[StrictStr, ...] = Field(min_length=1, max_length=20)

    @field_validator("fact_ids")
    @classmethod
    def validate_fact_ids(cls, value: tuple[str, ...]) -> tuple[str, ...]:
        if any(not fact_id.strip() or len(fact_id) > 200 for fact_id in value):
            raise ValueError("fact_ids must contain bounded non-empty strings")
        if len(value) != len(set(value)):
            raise ValueError("fact_ids must be unique within a claim")
        return value


class StructuredAnswerDraft(BaseModel):
    """Exact JSON contract expected from the structured answering LLM call."""

    model_config = ConfigDict(frozen=True, extra="forbid", str_strip_whitespace=True)

    context_version: StrictStr = Field(min_length=1, max_length=1_000)
    claims: tuple[StructuredClaim, ...] = Field(min_length=1, max_length=20)
    caveats: tuple[StrictStr, ...] = Field(default=(), max_length=10)
    suggested_questions: tuple[StrictStr, ...] = Field(default=(), max_length=5)

    @field_validator("caveats", "suggested_questions")
    @classmethod
    def validate_bounded_text(cls, value: tuple[str, ...]) -> tuple[str, ...]:
        if any(not item.strip() or len(item) > 1_000 for item in value):
            raise ValueError("items must be bounded non-empty strings")
        return value


def parse_structured_answer(payload: str | bytes | bytearray | Mapping[str, Any]) -> StructuredAnswerDraft:
    """Parse LLM output using the exact structured-answer schema."""

    if isinstance(payload, (str, bytes, bytearray)):
        return StructuredAnswerDraft.model_validate_json(payload)
    if isinstance(payload, Mapping):
        return StructuredAnswerDraft.model_validate(dict(payload))
    raise TypeError("structured answer payload must be JSON text or a mapping")


_CAUSAL_PATTERNS = (
    re.compile(r"(?:が|の)原因"),
    re.compile(r"(?:が|の)要因(?:である|です|だ|となる)"),
    re.compile(r"(?:すれば|すると|によって)\s*必ず(?:改善|向上|増加|減少|解決)"),
    re.compile(r"因果関係(?:がある|が存在する|を示す|が認められる)"),
    re.compile(r"影響を与え(?:る|ます|た)"),
    re.compile(r"(?:改善|向上|増加|減少|悪化|解決)につなが(?:る|ります|った)"),
    re.compile(r"効果があ(?:る|ります|った)"),
    re.compile(r"(?:増やせば|減らせば|高めれば|低めれば).{0,24}(?:増える|減る|改善する|悪化する)"),
    re.compile(
        r"(?:が|を)(?:増える|減る|改善する|悪化する|増加する|減少する)と"
        r".{0,32}?(?:増える|減る|改善|悪化|増加|減少)"
    ),
)
_CAUSAL_QUALIFIERS = (
    "ではない",
    "ではありません",
    "とは限らない",
    "とは限りません",
    "とは断定できない",
    "とは断定できません",
    "と断定できない",
    "と断定できません",
    "とは言えない",
    "とは言えません",
    "かは不明",
    "かは分からない",
    "かはわからない",
    "可能性にとどまる",
    "可能性にとどまります",
    "を示さない",
    "を保証しない",
)
_POLICY_ASSERTION_PATTERNS = (
    re.compile(r"(?:実施す|取り組む|推進す|す)べき"),
    re.compile(r"(?:が|は)有効(?:です|である|だ)"),
    re.compile(r"優先(?:して|的に)(?:実施|取り組(?:み|む))"),
    re.compile(r"効果が(?:見込める|期待できる)"),
    re.compile(r"施策で人口が(?:増える|増加する)"),
)


def _has_prohibited_causal_claim(text: str) -> bool:
    for pattern in _CAUSAL_PATTERNS:
        for match in pattern.finditer(text):
            suffix = text[match.end() : match.end() + 16]
            if not any(suffix.startswith(qualifier) for qualifier in _CAUSAL_QUALIFIERS):
                return True
    return False


def _has_prohibited_policy_assertion(text: str) -> bool:
    for pattern in _POLICY_ASSERTION_PATTERNS:
        for match in pattern.finditer(text):
            suffix = text[match.end() : match.end() + 16]
            if not any(suffix.startswith(qualifier) for qualifier in _CAUSAL_QUALIFIERS):
                return True
    return False


def _forbids_causal_interpretation(limitations: tuple[str, ...]) -> bool:
    return any(
        "因果" in limitation
        and any(
            term in limitation
            for term in ("示さない", "できない", "保証しない", "不明", "ではない")
        )
        for limitation in limitations
    )


def _numeric_values(value: object, *, field_name: str = "") -> tuple[tuple[float, bool], ...]:
    if isinstance(value, bool) or value is None:
        return ()
    if isinstance(value, str):
        pairs: list[tuple[float, bool]] = []
        for match in _NUMBER_RE.finditer(value):
            token, percent_token = match.groups()
            number = float(token.replace(",", "").replace("\u2212", "-"))
            pairs.append((number / 100.0, True) if percent_token else (number, False))
        return tuple(pairs)
    if isinstance(value, Real):
        percent_convertible = any(
            token in field_name for token in ("ratio", "variance", "r_squared")
        )
        return ((float(value), percent_convertible),)
    if isinstance(value, Mapping):
        nested = tuple(
            pair
            for key, item in value.items()
            for pair in _numeric_values(item, field_name=key)
        )
        threshold_percentages = tuple(
            (float(match.group(1)) / 100.0, True)
            for key in value
            if (match := re.fullmatch(r"threshold_(\d{1,3})_count", key))
        )
        return nested + threshold_percentages
    if isinstance(value, tuple):
        return tuple(pair for item in value for pair in _numeric_values(item, field_name=field_name))
    return ()


def _number_is_grounded(
    token: str,
    percent: bool,
    evidence_values: tuple[tuple[float, bool], ...],
) -> bool:
    for value, percent_convertible in evidence_values:
        candidates = (value * 100.0, value) if percent and percent_convertible else (value,)
        if any(_numeric_token_matches_value(token, candidate) for candidate in candidates):
            return True
    return False


def _numeric_token_matches_value(token: str, value: float) -> bool:
    normalised = token.replace(",", "").replace("\u2212", "-")
    mentioned = float(normalised)
    decimals = len(normalised.rsplit(".", 1)[1]) if "." in normalised else 0
    tolerance = 0.5 * (10 ** -decimals) + 1e-12
    return math.isclose(mentioned, value, rel_tol=0.0, abs_tol=tolerance)


def _first_ungrounded_number(
    text: str,
    evidence_values: tuple[tuple[float, bool], ...],
) -> str | None:
    for match in _NUMBER_RE.finditer(text):
        token, percent_token = match.groups()
        prefix = text[max(0, match.start() - 2) : match.start()]
        suffix_text = text[match.end() :].lstrip()
        if prefix.endswith("第") and suffix_text.startswith(("主成分", "段階")):
            continue
        if suffix_text.startswith(("象限", "段階", "件", "つ", "位", "年")):
            continue
        if not _number_is_grounded(token, bool(percent_token), evidence_values):
            return f"{token}{'%' if percent_token else ''}"
    return None


def _normalise_field_value(value: object) -> tuple[str, ...]:
    if isinstance(value, bool) or value is None:
        return ()
    if isinstance(value, (str, int)):
        normalised = str(value).strip()
        return (normalised,) if normalised else ()
    if isinstance(value, tuple):
        return tuple(
            item
            for nested in value
            for item in _normalise_field_value(nested)
        )
    return ()


def _cited_field_values(facts: tuple[CapabilityFact, ...], field_name: str) -> frozenset[str]:
    values: set[str] = set()
    for fact in facts:
        for source in (fact.arguments, fact.values):
            values.update(_normalise_field_value(source.get(field_name)))
            if field_name == "component":
                values.update(_normalise_field_value(source.get("dominant_component")))
            if field_name == "region":
                values.update(_normalise_field_value(source.get("compare_region")))
            if field_name == "target":
                # Overview facts store metric names separately while claims extract them as targets.
                values.update(_normalise_field_value(source.get("metric")))
    return frozenset(values)


def _mentioned_regions(text: str) -> frozenset[str]:
    regions = {match.group(1) for match in _NAMED_REGION_RE.finditer(text)}
    for match in _REGION_RE.finditer(text):
        candidate = match.group(1)
        topic_match = re.search(
            r"(?:は|が)([一-龥ぁ-んァ-ヶー]{2,12}(?:都|道|府|県|市|区|町|村))$",
            candidate,
        )
        regions.add(topic_match.group(1) if topic_match else candidate)
    return frozenset(regions)


def _mentioned_field_values(text: str, field_name: str) -> frozenset[str]:
    if field_name == "region":
        return _mentioned_regions(text)
    if field_name == "component":
        return frozenset(
            value
            for match in _COMPONENT_RE.finditer(text)
            for value in (match.group(1) or match.group(2),)
        )
    if field_name == "rank":
        ranks = {
            match.group(1) or match.group(2)
            for match in _RANK_RE.finditer(text)
        }
        if "最上位" in text:
            ranks.add("1")
        return frozenset(ranks)
    if field_name == "quadrant":
        return frozenset(
            _QUADRANT_ALIASES.get(match.group(1), match.group(1))
            for match in _QUADRANT_RE.finditer(text)
        )
    values = {
        value
        for pattern in _EXPLICIT_FIELD_PATTERNS[field_name]
        for match in pattern.finditer(text)
        if (value := match.group(1).strip())
    }
    relation_group = 1 if field_name == "target" else 2
    values.update(
        match.group(relation_group).strip("「」『』")
        for match in _IMPACT_RELATION_RE.finditer(text)
    )
    if field_name == "feature":
        values.update(
            match.group(1).strip("「」『』")
            for match in _TWODMAP_REGION_TOPIC_FEATURE_RE.finditer(text)
        )
        values.update(
            candidate
            for match in _TWODMAP_FEATURE_RE.finditer(text)
            for candidate in (match.group(1).strip("「」『』"),)
            if "説明変数" not in candidate and "目的変数" not in candidate
            and candidate not in {"横軸", "縦軸", "x軸", "y軸", "X軸", "Y軸"}
            and not candidate.endswith("で")
            and re.search(r"(?:都|道|府|県|市|区|町|村)の", candidate) is None
        )
        values.difference_update(
            {
                "説明変数",
                "特徴量",
                "変数",
                "項目",
                "標準化値",
                "寄与度",
                "座標",
                "象限",
            }
        )
    if field_name == "target":
        values.update(match.group(1).strip("「」『』") for match in _TWODMAP_TARGET_RE.finditer(text))
    return frozenset(values)


def _first_ungrounded_field(
    text: str,
    cited_facts: tuple[CapabilityFact, ...],
) -> tuple[str, str] | None:
    # Method facts intentionally describe generic examples such as PC1 and do
    # not refer to one current-analysis field value.
    if all(
        fact.capability_name == "get_pca_interpretation_guidance"
        for fact in cited_facts
    ):
        return None

    for field_name in ("region", "target", "feature", "component", "rank", "quadrant"):
        mentioned = _mentioned_field_values(text, field_name)
        if not mentioned:
            continue
        allowed = _cited_field_values(cited_facts, field_name)
        unsupported = sorted(mentioned - allowed)
        if unsupported:
            return field_name, unsupported[0]
    return None


def _coefficient_contract_error(
    text: str,
    cited_facts: tuple[CapabilityFact, ...],
) -> tuple[str, str] | None:
    """Require Impact coefficient claims to preserve unit and standardization.

    The check is intentionally limited to numeric claims citing a coefficient
    fact, so PCA loadings and direction-only Impact explanations are unchanged.
    """

    coefficient_facts = tuple(
        fact
        for fact in cited_facts
        if isinstance(fact.values.get("coefficient"), Real)
        and not isinstance(fact.values.get("coefficient"), bool)
    )
    if not coefficient_facts or _NUMBER_RE.search(text) is None:
        return None

    units = {
        unit.strip()
        for fact in coefficient_facts
        for unit in (fact.values.get("unit"), fact.values.get("coefficient_unit"))
        if isinstance(unit, str) and unit.strip()
    }
    if units and not any(unit in text for unit in units):
        return "missing_coefficient_unit", "coefficient claim must include the cited unit"

    has_standardization_fact = any(
        isinstance(fact.values.get("standardization"), str)
        and fact.values.get("standardization", "").strip()
        for fact in coefficient_facts
    )
    if has_standardization_fact and any(
        phrase in text for phrase in ("未標準化", "実数1単位", "元の値1単位", "実測値1単位")
    ):
        return (
            "incorrect_standardization_context",
            "coefficient claim contradicts the cited standardized input scale",
        )
    if (
        has_standardization_fact
        and not any("標準化" in unit for unit in units)
        and "標準化" not in text
    ):
        return (
            "missing_standardization_context",
            "coefficient claim must identify the standardized input scale",
        )
    return None


def _twodmap_axis_mentions(text: str) -> tuple[tuple[str, str, str], ...]:
    mentions: list[tuple[str, str, str]] = []
    for match in _TWODMAP_AXIS_VALUE_RE.finditer(text):
        axis_label = match.group("axis")
        axis = "x" if axis_label in {"横軸", "x軸", "X軸", "ｘ軸", "Ｘ軸"} else "y"
        mentions.append((axis, match.group("value"), match.group("context")))
    return tuple(mentions)


def _twodmap_contract_error(
    text: str,
    cited_facts: tuple[CapabilityFact, ...],
) -> tuple[str, str] | None:
    twodmap_facts = tuple(
        fact for fact in cited_facts if fact.capability_name.startswith("get_twodmap_")
    )
    if not twodmap_facts:
        return None
    if any(
        phrase in text
        for phrase in ("横軸は寄与度", "x軸は寄与度", "X軸は寄与度", "縦軸は標準化値", "y軸は標準化値", "Y軸は標準化値")
    ):
        return "incorrect_twodmap_axis", "claim swaps the TwoDMap x/y axis meanings"
    for axis, token, local_context in _twodmap_axis_mentions(text):
        expected_values = tuple(
            float(value)
            for fact in twodmap_facts
            for value in (fact.values.get(axis),)
            if isinstance(value, Real) and not isinstance(value, bool)
        )
        if expected_values and not any(
            _numeric_token_matches_value(token, expected) for expected in expected_values
        ):
            return (
                f"incorrect_twodmap_{axis}_value",
                f"{axis} coordinate claim does not match its cited value",
            )

        units = {
            unit.strip()
            for fact in twodmap_facts
            for unit in (fact.values.get(f"{axis}_unit"),)
            if isinstance(unit, str) and unit.strip()
        }
        if units and not any(unit in local_context for unit in units):
            return (
                f"missing_twodmap_{axis}_unit",
                f"{axis} coordinate claim must include its cited unit",
            )
    return None


def _simulation_contract_error(
    text: str,
    cited_facts: tuple[CapabilityFact, ...],
) -> tuple[str, str] | None:
    simulation_facts = tuple(
        fact for fact in cited_facts if fact.capability_name.startswith("get_simulation_")
    )
    if not simulation_facts:
        return None
    if any(
        phrase in text
        for phrase in (
            "政策効果を保証します",
            "実現後の効果を保証します",
            "結果どおりになります",
            "必ず実現します",
        )
    ):
        return (
            "prohibited_simulation_guarantee",
            "Simulation facts do not guarantee policy or realised effects",
        )

    field_for_label = {
        "変更前": "before_predicted",
        "変更前予測値": "before_predicted",
        "変更前の予測値": "before_predicted",
        "実測値": "before_actual",
        "変更後": "after",
        "変更後試算値": "after",
        "変更後の試算値": "after",
        "予測変化量": "delta",
        "試算変化量": "delta",
        "変化量": "delta",
    }
    mentions = tuple(_SIMULATION_VALUE_RE.finditer(text))
    if mentions and not any(term in text for term in ("予測", "試算", "what-if", "モデル")):
        return (
            "missing_simulation_prediction_context",
            "Simulation values must be identified as model predictions or what-if estimates",
        )
    for match in mentions:
        field = field_for_label[match.group("label")]
        value_fields = (field,)
        if field == "delta":
            value_fields = ("delta", "prediction_delta")
        expected_values = tuple(
            float(value)
            for fact in simulation_facts
            for name in value_fields
            for value in (fact.values.get(name),)
            if isinstance(value, Real) and not isinstance(value, bool)
        )
        if expected_values and not any(
            _numeric_token_matches_value(match.group("value"), expected)
            for expected in expected_values
        ):
            return (
                f"incorrect_simulation_{field}_value",
                f"{field} claim does not match its cited value",
            )

        unit_fields = ("unit",) if field != "delta" else ("unit", "prediction_unit")
        units = {
            unit.strip()
            for fact in simulation_facts
            for name in unit_fields
            for unit in (fact.values.get(name),)
            if isinstance(unit, str) and unit.strip()
        }
        if units and not any(unit in match.group("context") for unit in units):
            return (
                f"missing_simulation_{field}_unit",
                f"{field} claim must include its cited unit",
            )
    return None


_SIMULATION_NUMBER_UNIT_RE = re.compile(
    r"(?P<value>[+\-\u2212]?\d[\d,]*(?:\.\d+)?)\s*"
    r"(?P<unit>%ポイント|偏差値|元データ単位|%)?"
)


def _simulation_entity_aliases(
    fact: CapabilityFact,
) -> tuple[str, ...]:
    values = fact.values
    aliases: list[str] = []
    feature = values.get("feature")
    if isinstance(feature, str) and feature:
        aliases.append(feature)
    component = values.get("component")
    if isinstance(component, int) and not isinstance(component, bool):
        aliases.extend((f"PC{component}", f"第{component}主成分", f"主成分{component}"))
    label = values.get("label")
    if isinstance(label, str) and label:
        aliases.append(label)
    return tuple(dict.fromkeys(aliases))


def _facts_named_in_simulation_clause(
    clause: str,
    facts: tuple[CapabilityFact, ...],
) -> tuple[CapabilityFact, ...]:
    return tuple(
        fact
        for fact in facts
        if any(_simulation_alias_pattern(alias).search(clause) for alias in _simulation_entity_aliases(fact))
    )


def _simulation_alias_pattern(alias: str) -> re.Pattern[str]:
    return re.compile(
        rf"(?<![一-龥ァ-ヶーA-Za-z0-9々]){re.escape(alias)}"
        rf"(?![一-龥ァ-ヶーA-Za-z0-9々])",
        re.IGNORECASE,
    )


def _simulation_role_mentions(
    clause: str,
) -> tuple[tuple[str, str | None, str], ...]:
    mentions: list[tuple[str, str | None, str]] = []
    for match in _SIMULATION_NUMBER_UNIT_RE.finditer(clause):
        prefix = clause[max(0, match.start() - 20):match.start()]
        suffix = clause[match.end():match.end() + 20]
        context = prefix + suffix
        role = "other"
        if any(term in context for term in ("指定変更", "変更量", "変更率", "変え", "引上", "引き上", "引下", "引き下")):
            role = "requested_change"
        if any(term in context for term in ("個別変化", "予測変化", "予測への", "寄与", "効果")):
            role = "prediction_delta"
        mentions.append((match.group("value"), match.group("unit"), role))
    return tuple(mentions)


def _without_simulation_entity_aliases(
    clause: str,
    facts: tuple[CapabilityFact, ...],
) -> str:
    masked = clause
    aliases = sorted(
        {
            alias
            for fact in facts
            for alias in _simulation_entity_aliases(fact)
        },
        key=len,
        reverse=True,
    )
    for alias in aliases:
        masked = _simulation_alias_pattern(alias).sub(
            lambda match: " " * len(match.group()), masked
        )
    return masked


def _simulation_changed_input_error(
    text: str,
    cited_facts: tuple[CapabilityFact, ...],
) -> tuple[str, str] | None:
    changed_facts = tuple(
        fact
        for fact in cited_facts
        if fact.capability_name == "get_simulation_changed_inputs"
    )
    if not changed_facts:
        return None

    for sentence in re.split(r"[。\n]", text):
        carried: CapabilityFact | None = None
        for clause in re.split(r"[、,]", sentence):
            if not clause.strip():
                continue
            named = _facts_named_in_simulation_clause(clause, changed_facts)
            if len(named) > 1:
                return (
                    "ambiguous_simulation_change_entity",
                    "one clause refers to multiple Simulation change entities",
                )
            fact = named[0] if named else carried
            if named:
                carried = named[0]
            mentions = _simulation_role_mentions(
                _without_simulation_entity_aliases(clause, changed_facts)
            )

            if fact is None:
                if any(term in clause for term in ("目的変数", "人口増減率", "社会増減率", "自然増減率")):
                    requested_values = tuple(
                        float(item.values["requested_change"])
                        for item in changed_facts
                        if isinstance(item.values.get("requested_change"), Real)
                        and not isinstance(item.values.get("requested_change"), bool)
                    )
                    if any(
                        role != "other"
                        and any(_numeric_token_matches_value(token, value) for value in requested_values)
                        for token, _unit, role in mentions
                    ):
                        return (
                            "misused_requested_change_as_target_effect",
                            "a requested input change is presented as a target effect",
                        )
                unknown_subject = re.match(
                    r"\s*([^、。\s]{1,50}?)(?:の)?(?:指定変更|変更量|変更率)",
                    clause,
                )
                if unknown_subject is not None and mentions:
                    return (
                        "ungrounded_feature",
                        unknown_subject.group(1).strip("「」『』"),
                    )
                continue

            values = fact.values
            arrow = re.search(
                r"([+\-\u2212]?\d[\d,]*(?:\.\d+)?)\D{0,12}から\D{0,12}"
                r"([+\-\u2212]?\d[\d,]*(?:\.\d+)?)\D{0,12}へ",
                clause,
            )
            if arrow is not None and isinstance(values.get("value_before"), Real):
                if not (
                    _numeric_token_matches_value(arrow.group(1), float(values["value_before"]))
                    and _numeric_token_matches_value(arrow.group(2), float(values["value_after"]))
                ):
                    return (
                        "incorrect_simulation_value_order",
                        "before and after values do not match the selected change",
                    )

            for token, unit, role in mentions:
                if role == "other":
                    continue
                field = "requested_change" if role == "requested_change" else "prediction_delta"
                expected = values.get(field)
                if not isinstance(expected, Real) or isinstance(expected, bool):
                    continue
                if not _numeric_token_matches_value(token, float(expected)):
                    other_match = any(
                        isinstance(other.values.get(field), Real)
                        and not isinstance(other.values.get(field), bool)
                        and _numeric_token_matches_value(token, float(other.values[field]))
                        for other in changed_facts
                        if other.fact_id != fact.fact_id
                    )
                    return (
                        "cross_fact_simulation_value" if other_match else f"incorrect_simulation_{field}",
                        f"{field} does not match the named Simulation change",
                    )
                unit_field = (
                    "requested_change_unit" if role == "requested_change" else "prediction_unit"
                )
                expected_unit = values.get(unit_field)
                if isinstance(expected_unit, str) and expected_unit and unit != expected_unit:
                    return (
                        f"incorrect_simulation_{field}_unit",
                        f"{field} must use the cited unit",
                    )
    return None


@dataclass(frozen=True, slots=True)
class RejectedClaim:
    claim_index: int
    code: str
    detail: str

    def to_dict(self) -> dict[str, object]:
        return {
            "claim_index": self.claim_index,
            "code": self.code,
            "detail": self.detail,
        }


@dataclass(frozen=True, slots=True)
class StructuredAnswerValidation:
    """Accepted claims plus bounded diagnostics for claims that were removed."""

    claims: tuple[StructuredClaim, ...]
    rejected_claims: tuple[RejectedClaim, ...]
    fallback_answer: str | None

    @property
    def partial(self) -> bool:
        return bool(self.claims and self.rejected_claims)

    @property
    def answer(self) -> str:
        if self.fallback_answer is not None:
            return self.fallback_answer
        return "\n\n".join(claim.text for claim in self.claims)

    @property
    def fact_ids(self) -> tuple[str, ...]:
        return tuple(
            dict.fromkeys(
                fact_id
                for claim in self.claims
                for fact_id in claim.fact_ids
            )
        )

    @property
    def warning(self) -> str | None:
        return PARTIAL_ANSWER_WARNING if self.partial else None

    def to_dict(self) -> dict[str, object]:
        return {
            "answer": self.answer,
            "claims": [claim.model_dump(mode="json") for claim in self.claims],
            "fact_ids": list(self.fact_ids),
            "partial": self.partial,
            "warning": self.warning,
            "rejected_claims": [item.to_dict() for item in self.rejected_claims],
            "fallback": self.fallback_answer is not None,
        }


def validate_structured_answer(
    draft: StructuredAnswerDraft,
    fact_pack: CapabilityFactPack,
    *,
    current_context_version: str | None = None,
) -> StructuredAnswerValidation:
    """Keep grounded claims and remove only claims with unknown/stale facts."""

    expected_context = current_context_version or fact_pack.context_version
    stale = (
        draft.context_version != fact_pack.context_version
        or expected_context != fact_pack.context_version
    )
    if stale:
        rejected = tuple(
            RejectedClaim(index, "stale_context", "claim uses an outdated analysis context")
            for index, _claim in enumerate(draft.claims)
        )
        return StructuredAnswerValidation((), rejected, STALE_CONTEXT_FALLBACK)

    facts_by_id = {fact.fact_id: fact for fact in fact_pack.facts}
    known_ids = set(facts_by_id)
    accepted: list[StructuredClaim] = []
    rejected: list[RejectedClaim] = []
    for index, claim in enumerate(draft.claims):
        unknown_ids = tuple(fact_id for fact_id in claim.fact_ids if fact_id not in known_ids)
        if unknown_ids:
            rejected.append(
                RejectedClaim(
                    index,
                    "unknown_fact_id",
                    f"unknown fact IDs: {', '.join(unknown_ids)}",
                )
            )
            continue

        cited_facts = tuple(facts_by_id[fact_id] for fact_id in claim.fact_ids)
        ungrounded_field = _first_ungrounded_field(claim.text, cited_facts)
        if ungrounded_field is not None:
            field_name, value = ungrounded_field
            rejected.append(
                RejectedClaim(
                    index,
                    f"ungrounded_{field_name}",
                    value,
                )
            )
            continue

        limitations = tuple(
            dict.fromkeys(
                limitation
                for fact in cited_facts
                for limitation in fact.limitations
            )
        )
        if _forbids_causal_interpretation(limitations) and _has_prohibited_causal_claim(claim.text):
            rejected.append(
                RejectedClaim(
                    index,
                    "prohibited_causal_claim",
                    "claim exceeds the cited facts' interpretation limits",
                )
            )
            continue

        if SUMMARY_POLICY_LIMITATION in limitations and _has_prohibited_policy_assertion(claim.text):
            rejected.append(
                RejectedClaim(
                    index,
                    "prohibited_policy_assertion",
                    "claim exceeds the cited facts' policy interpretation limits",
                )
            )
            continue

        coefficient_error = _coefficient_contract_error(claim.text, cited_facts)
        if coefficient_error is not None:
            code, detail = coefficient_error
            rejected.append(RejectedClaim(index, code, detail))
            continue

        twodmap_error = _twodmap_contract_error(claim.text, cited_facts)
        if twodmap_error is not None:
            code, detail = twodmap_error
            rejected.append(RejectedClaim(index, code, detail))
            continue

        simulation_error = _simulation_contract_error(claim.text, cited_facts)
        if simulation_error is not None:
            code, detail = simulation_error
            rejected.append(RejectedClaim(index, code, detail))
            continue

        simulation_changed_input_error = _simulation_changed_input_error(
            claim.text, cited_facts
        )
        if simulation_changed_input_error is not None:
            code, detail = simulation_changed_input_error
            rejected.append(RejectedClaim(index, code, detail))
            continue

        evidence_values = tuple(
            pair
            for fact in cited_facts
            for pair in _numeric_values(fact.values)
        )
        ungrounded_number = _first_ungrounded_number(claim.text, evidence_values)
        if ungrounded_number is not None:
            rejected.append(
                RejectedClaim(
                    index,
                    "ungrounded_number",
                    ungrounded_number,
                )
            )
            continue
        accepted.append(claim)

    fallback = None if accepted else UNGROUNDED_ANSWER_FALLBACK
    return StructuredAnswerValidation(tuple(accepted), tuple(rejected), fallback)
