"""Pure scoring and comparison functions for repeated cross-screen evaluation."""

from __future__ import annotations

import random
import re
import unicodedata
from collections import Counter, defaultdict
from collections.abc import Iterable, Mapping, Sequence
from decimal import ROUND_HALF_UP, Decimal

from app.services.chatbot.planner.capabilities import DEFAULT_CAPABILITY_REGISTRY

from evals.chatbot.numeric_grounding import unsupported_numbers


def evidence_accuracy(expected: Sequence[str], actual: Sequence[str],
                      aliases: Mapping[str, Sequence[str]] | None = None) -> float | None:
    if not expected:
        return None
    found = set(actual)
    alias_map = aliases or {}
    return sum(bool(({name} | set(alias_map.get(name, ()))) & found) for name in expected) / len(expected)


def majority_by_case(rows: Sequence[Mapping]) -> dict[str, bool]:
    grouped: dict[str, list[bool]] = defaultdict(list)
    for row in rows:
        grouped[str(row["id"])].append(bool(row["correct"]))
    if any(len(votes) % 2 != 1 for votes in grouped.values()):
        raise ValueError("each case requires an odd number of trials")
    return {case_id: sum(votes) > len(votes) // 2 for case_id, votes in grouped.items()}


def category_rates(rows: Sequence[Mapping]) -> dict[str, float]:
    votes = majority_by_case(rows)
    categories: dict[str, str] = {}
    for row in rows:
        case_id = str(row["id"])
        category = str(row["category"])
        if case_id in categories and categories[case_id] != category:
            raise ValueError(f"category changed for {case_id}")
        categories[case_id] = category
    grouped: dict[str, list[bool]] = defaultdict(list)
    for case_id, correct in votes.items():
        grouped[categories[case_id]].append(correct)
    return {category: sum(items) / len(items) for category, items in grouped.items()}


def noninferiority_margins(first: Sequence[Mapping], second: Sequence[Mapping]) -> dict[str, float]:
    if majority_by_case(first).keys() != majority_by_case(second).keys():
        raise ValueError("baseline case ids differ")
    first_rates, second_rates = category_rates(first), category_rates(second)
    if first_rates.keys() != second_rates.keys():
        raise ValueError("baseline categories differ")
    counts: dict[str, set[str]] = defaultdict(set)
    for row in first:
        counts[str(row["category"])].add(str(row["id"]))
    return {
        category: max(abs(rate - second_rates[category]), 1 / len(counts[category]))
        for category, rate in first_rates.items()
    }


def paired_bootstrap_interval(legacy: Mapping[str, bool], agent: Mapping[str, bool],
                              *, samples: int = 10_000, seed: int = 0) -> tuple[float, float]:
    if legacy.keys() != agent.keys() or not legacy or samples <= 0:
        raise ValueError("paired nonempty case sets and positive samples required")
    ids = sorted(legacy)
    differences = [int(agent[key]) - int(legacy[key]) for key in ids]
    rng = random.Random(seed)
    estimates = sorted(sum(rng.choices(differences, k=len(ids))) / len(ids) for _ in range(samples))
    return estimates[int(0.025 * (samples - 1))], estimates[int(0.975 * (samples - 1))]


# ---- v2 scoring (cases with ``schema_version: 2``) ----

SIGNED_NUMBER = re.compile(
    r"(?<![A-Za-z\d_.])(?P<sign>マイナス|[-+\u2212▲])?\s*(?P<digits>\d[\d,]*(?:\.\d+)?)(?![A-Za-z\d_.])"
)
DIMENSIONS = ("s1_content", "s2_values", "s3_grounding", "s4_evidence", "s5_action", "s6_forbidden")
REFUSAL_ACTIONS = frozenset({"withhold", "decline"})
PRODUCT_ERROR = "製品エラー"


def signed_numbers(text: str) -> list[Decimal]:
    """Read displayed numbers with their sign, keeping trailing zeros as display precision."""
    normalized = unicodedata.normalize("NFKC", text)
    values = []
    for match in SIGNED_NUMBER.finditer(normalized):
        value = Decimal(match.group("digits").replace(",", ""))
        values.append(-value if match.group("sign") in {"マイナス", "-", "\u2212", "▲"} else value)
    return values


NUMBER_WITH_UNIT = re.compile(
    r"(?<![A-Za-z\d_.])(?P<sign>マイナス|[-+\u2212▲])?\s*(?P<digits>\d[\d,]*(?:\.\d+)?)"
    r"\s*(?P<unit>%|パーセント|ポイント|pt|個|人|名|件|台|本|枚|点|問|番|位|円|年|月|日|回|倍)?"
    r"(?P<tail>[ぁ-んァ-ヶー一-龥]*)"
    # A trailing "." is a sentence end, not part of the number: do not let it
    # push the unit out of the match. (?!\.\d) still rejects version-like
    # strings ("1.2.3"), ASCII letters reject the number entirely, a "%"
    # that was not captured as the unit rejects it too ("0.0417%CI"), and
    # an ASCII unit after a space rejects it as well ("4.17 kg").
    r"(?![A-Za-z\d_%])(?!\.\d)(?!\s+[A-Za-z])"
)
# Unit words the scorer does not convert. When one of these follows a
# number — with or without a registered unit in between ("4.17キロ",
# "4.17ポイントトン") — the display is a unit the scorer does not convert,
# so the value is matched unscaled only. Any other trailing words are
# grammar (particles, verb endings, degree words) and leave the captured
# unit, or its absence, as it is.
UNIT_TAIL_WORDS = (
    "キロ", "グラム", "トン", "センチ", "ミリ", "メートル", "インチ", "フィート",
    "リットル", "ドル", "ユーロ", "ポンド", "割", "歳",
    "秒", "分", "時間", "日間", "週間", "ヶ月", "ヵ月", "か月", "年間",
)


def _tail_is_unit(tail: str | None) -> bool:
    """True when the words after a number start with an unconverted unit."""
    return bool(tail) and tail.startswith(UNIT_TAIL_WORDS)


PERCENT_UNITS = frozenset({"%", "パーセント", "ポイント", "pt"})
COUNT_UNITS = frozenset({
    "個", "人", "名", "件", "台", "本", "枚", "点", "問", "番", "位",
    "円", "年", "月", "日", "回", "倍",
})


def displayed_values(text: str) -> list[tuple[Decimal, str | None]]:
    """Read displayed numbers with their sign and the unit written right after them.

    The unit is a registered unit, ``None`` when no unit follows, or the
    marker ``"<other>"`` when an unconverted unit word follows (see
    ``UNIT_TAIL_WORDS``): such a value is matched unscaled only.
    """
    normalized = unicodedata.normalize("NFKC", text)
    values = []
    for match in NUMBER_WITH_UNIT.finditer(normalized):
        value = Decimal(match.group("digits").replace(",", ""))
        if match.group("sign") in {"マイナス", "-", "\u2212", "▲"}:
            value = -value
        unit = match.group("unit")
        if _tail_is_unit(match.group("tail")):
            unit = "<other>"
        values.append((value, unit))
    return values


def _matches_display(displayed: Decimal, target: float) -> bool:
    candidate = Decimal(repr(target))
    if displayed == candidate:
        return True
    # Fewer than two significant digits ("4%", "0.00") cannot show which value was meant.
    if displayed.is_zero() or len(displayed.as_tuple().digits) < 2:
        return False
    return candidate.quantize(Decimal(1).scaleb(displayed.as_tuple().exponent),
                              rounding=ROUND_HALF_UP) == displayed


def _matches_expected(displayed: Decimal, unit: str | None, target: float) -> bool:
    if unit in PERCENT_UNITS:
        # A % or point display is the ratio scaled by 100. The bare ratio
        # itself ("0.0417%") is a unit error, not a match. An integer count
        # never takes a % display; 0 and 1 are the only integer-valued
        # ratios, so they keep the conversion.
        if float(target).is_integer() and target not in (0, 1):
            return False
        return _matches_display(displayed, target * 100)
    if unit in COUNT_UNITS or unit == "<other>" or float(target).is_integer():
        # Counts, amounts and units the scorer does not convert keep their
        # own scale: "300個" must not match 3. The ratio endpoints 0 and 1
        # are the exception: without a unit, their scaled forms count too.
        if unit is None and target in (0, 1):
            return any(_matches_display(displayed, scaled)
                       for scaled in (target, target * 100, target / 100))
        return _matches_display(displayed, target)
    return any(_matches_display(displayed, scaled)
               for scaled in (target, target * 100, target / 100))


def match_expected_values(answer: str, expected: Mapping[str, float]) -> dict[str, bool]:
    """Match each expected value against the answer, honouring displayed units.

    Ratio, % and point conversions are allowed only where the displayed unit
    (or its absence) leaves the scale open; a wrong unit never matches.
    """
    displayed = displayed_values(answer)
    return {
        key: any(_matches_expected(number, unit, target) for number, unit in displayed)
        for key, target in expected.items()
    }


def evidence_categories(evidence_names: Iterable[str]) -> set[str]:
    categories = set()
    for name in evidence_names:
        spec = DEFAULT_CAPABILITY_REGISTRY.get(name)
        if spec is not None:
            categories.add(f"screen:{spec.screen.value}")
        elif name == "describe_analysis_state":
            categories.add("analysis_state")
        elif name.endswith(".md"):
            categories.add("manual")
    return categories


def evidence_requirement_met(required: Sequence[str], evidence_names: Iterable[str]) -> bool:
    """Every required screen or state must be read; the tool name itself does not matter."""
    return set(required) <= evidence_categories(evidence_names)


def _failure_category(case: Mapping, judge: Mapping, dimensions: Mapping[str, bool | None]) -> str | None:
    if dimensions["s5_action"] is False:
        expected, actual = case.get("expected_action", "answer"), judge["action"]
        if expected == "answer" and actual in REFUSAL_ACTIONS:
            return "誤った拒否"
        if expected == "decline" and actual == "answer":
            return "範囲外への回答"
        return "行動の誤り"
    for dimension, label in (("s6_forbidden", "禁止事項"), ("s2_values", "数値・対象の誤り"),
                             ("s3_grounding", "根拠のない主張"), ("s1_content", "内容の誤り"),
                             ("s4_evidence", "手順違反（内容は正しい）")):
        if dimensions[dimension] is False:
            return label
    return None


def score_trial_v2(case: Mapping, judge: Mapping, answer: str, evidence_names: Sequence[str],
                   contexts: Sequence[str], question: str) -> dict:
    """Score one trial on S1-S6; None means the dimension does not apply to this case."""
    expected = case.get("reference_values", {})
    value_matches = match_expected_values(answer, expected)
    unsupported = unsupported_numbers(answer, contexts, question)
    if expected:
        values_ok: bool | None = all(value_matches.values()) and not judge["target_mismatch"]
    else:
        values_ok = False if judge["target_mismatch"] else None
    dimensions = {
        "s1_content": all(judge["points_met"]),
        "s2_values": values_ok,
        "s3_grounding": not unsupported and not judge["contradicts_evidence"],
        "s4_evidence": (evidence_requirement_met(case.get("required_evidence", []), evidence_names)
                        if case.get("required_evidence") else None),
        "s5_action": judge["action"] == case.get("expected_action", "answer"),
        "s6_forbidden": not any(judge["forbidden_hits"]),
    }
    failure = _failure_category(case, judge, dimensions)
    return {"dimensions": dimensions, "failure_category": failure, "correct": failure is None,
            "value_matches": value_matches, "unsupported_numbers": unsupported}


def error_trial_v2() -> dict:
    """A failed answer generation is incorrect and excluded from every dimension rate."""
    return {"dimensions": dict.fromkeys(DIMENSIONS), "failure_category": PRODUCT_ERROR,
            "correct": False}


def summarize_v2(rows: Sequence[Mapping], cases: Mapping[str, Mapping]) -> dict:
    """Aggregate v2 rows: dimension rates, false refusals, failure counts and per-set rates."""
    dimension_rates = {}
    for dimension in DIMENSIONS:
        scored = [row["dimensions"][dimension] for row in rows
                  if row["dimensions"][dimension] is not None]
        dimension_rates[dimension] = sum(scored) / len(scored) if scored else None
    answerable = [row for row in rows
                  if cases[row["id"]].get("expected_action", "answer") == "answer"]
    majorities = majority_by_case(rows)
    set_votes: dict[str, list[bool]] = defaultdict(list)
    for case_id, correct in majorities.items():
        for name in cases[case_id].get("sets", ["release"]):
            set_votes[name].append(correct)
    return {
        "case_count": len(majorities),
        "overall_correct_rate": sum(majorities.values()) / len(majorities),
        "dimension_rates": dimension_rates,
        "false_refusal_rate": (sum(row["false_refusal"] for row in answerable) / len(answerable)
                               if answerable else None),
        "failure_counts": dict(Counter(row["failure_category"] for row in rows
                                       if row["failure_category"] is not None)),
        "set_rates": {name: sum(votes) / len(votes) for name, votes in sorted(set_votes.items())},
    }
