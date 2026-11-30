"""Compose factual Simulation answers directly from capability facts."""

from __future__ import annotations

from dataclasses import dataclass
from numbers import Real

from app.services.chatbot.answer.display import (
    display_role_for_change,
    format_display_number,
    resolve_display_digits,
)
from app.services.chatbot.planner.facts import CapabilityFact, CapabilityFactPack
from app.services.chatbot.planner.simulation_question_intent import (
    AFTER,
    BEFORE_ACTUAL,
    BEFORE_PREDICTED,
    CHANGED_INPUTS,
    TOTAL_DELTA,
    SimulationAnswerIntent,
)


@dataclass(frozen=True, slots=True)
class SimulationFactAnswer:
    answer_text: str
    fact_ids: tuple[str, ...]
    caveats: tuple[str, ...]
    suggested_questions: tuple[str, ...]


def format_change_number(
    value: object,
    *,
    role: str = "prediction_delta",
    with_sign: bool = False,
    extra_digits: int = 0,
) -> str:
    if not isinstance(value, Real) or isinstance(value, bool):
        raise ValueError("Simulation answer value must be numeric")
    return format_display_number(
        float(value), role=role, with_sign=with_sign, extra_digits=extra_digits
    )


def _facts_for(
    fact_pack: CapabilityFactPack,
    capability_name: str,
) -> tuple[CapabilityFact, ...]:
    return tuple(
        fact for fact in fact_pack.facts if fact.capability_name == capability_name
    )


def _change_sentence(fact: CapabilityFact, extra_digits: dict[str, int]) -> str:
    values = fact.values
    target = str(values.get("target"))
    requested_role = display_role_for_change(values.get("mode"))
    requested = format_change_number(
        values.get("requested_change"), role=requested_role,
        extra_digits=extra_digits.get(requested_role, 0),
    )
    requested_unit = str(values.get("requested_change_unit"))
    delta = format_change_number(
        values.get("prediction_delta"), role="prediction_delta", with_sign=True,
        extra_digits=extra_digits.get("prediction_delta", 0),
    )
    prediction_unit = str(values.get("prediction_unit"))
    if values.get("change_type") == "feature":
        feature = str(values.get("feature"))
        before = format_change_number(
            values.get("value_before"), role="value_before",
            extra_digits=extra_digits.get("value_before", 0),
        )
        after = format_change_number(
            values.get("value_after"), role="value_after",
            extra_digits=extra_digits.get("value_after", 0),
        )
        value_unit = str(values.get("value_unit") or "")
        return (
            f"説明変数「{feature}」は{before}{value_unit}から{after}{value_unit}へ変更"
            f"（指定変更量{requested}{requested_unit}）し、{target}のモデル予測への"
            f"個別変化量は{delta}{prediction_unit}です。"
        )
    component = int(values.get("component"))
    label = str(values.get("label"))
    return (
        f"PC{component}（{label}）は{requested}{requested_unit}変更し、{target}の"
        f"モデル予測への個別変化量は{delta}{prediction_unit}です。"
    )


def compose_simulation_fact_answer(
    fact_pack: CapabilityFactPack,
    intent: SimulationAnswerIntent,
) -> SimulationFactAnswer:
    values_by_role: dict[str, list[float]] = {}
    for fact in fact_pack.facts:
        values = fact.values
        for field, role in (
            ("before_predicted", "before_predicted"),
            ("before_actual", "before_actual"),
            ("after", "after"),
            ("prediction_delta", "prediction_delta"),
            ("delta", "total_delta"),
            ("value_before", "value_before"),
            ("value_after", "value_after"),
        ):
            value = values.get(field)
            if isinstance(value, Real) and not isinstance(value, bool):
                values_by_role.setdefault(role, []).append(float(value))
        requested = values.get("requested_change")
        if isinstance(requested, Real) and not isinstance(requested, bool):
            values_by_role.setdefault(display_role_for_change(values.get("mode")), []).append(
                float(requested)
            )
    extra_digits = dict(resolve_display_digits(values_by_role))
    sentences: list[str] = []
    used: list[CapabilityFact] = []
    before_facts = _facts_for(fact_pack, "get_simulation_before_after")
    if before_facts:
        fact = before_facts[0]
        values = fact.values
        region = str(values.get("region"))
        target = str(values.get("target"))
        unit = str(values.get("unit"))
        parts: list[str] = []
        if BEFORE_PREDICTED in intent.requested_roles:
            parts.append(
                f"変更前のモデル予測値は{format_change_number(values.get('before_predicted'), role='before_predicted', extra_digits=extra_digits.get('before_predicted', 0))}{unit}"
            )
        if BEFORE_ACTUAL in intent.requested_roles:
            parts.append(f"変更前の実測値は{format_change_number(values.get('before_actual'), role='before_actual', extra_digits=extra_digits.get('before_actual', 0))}{unit}")
        if AFTER in intent.requested_roles:
            parts.append(f"変更後の試算値は{format_change_number(values.get('after'), role='after', extra_digits=extra_digits.get('after', 0))}{unit}")
        if parts:
            sentences.append(f"{region}の{target}について、" + "、".join(parts) + "です。")
            used.append(fact)

    if CHANGED_INPUTS in intent.requested_roles:
        change_facts = _facts_for(fact_pack, "get_simulation_changed_inputs")
        if change_facts:
            sentences.extend(_change_sentence(fact, extra_digits) for fact in change_facts)
            used.extend(change_facts)
        else:
            sentences.append("変更された説明変数・主成分はありません。")

    if TOTAL_DELTA in intent.requested_roles:
        delta_facts = _facts_for(fact_pack, "get_simulation_prediction_delta")
        if delta_facts:
            fact = delta_facts[0]
            values = fact.values
            delta = float(values.get("delta"))
            unit = str(values.get("unit"))
            if delta == 0:
                sentences.append("変更後のモデル予測値に変化はありません。")
            else:
                direction = "増加" if delta > 0 else "減少"
                sentences.append(
                    f"目的変数のモデル予測の総変化量は"
                    f"{format_change_number(delta, role='total_delta', with_sign=True, extra_digits=extra_digits.get('total_delta', 0))}{unit}（{direction}）です。"
                )
            used.append(fact)

    unique_used = tuple(dict.fromkeys(fact.fact_id for fact in used))
    caveats = tuple(dict.fromkeys(
        limitation for fact in used for limitation in fact.limitations
    ))
    return SimulationFactAnswer(
        answer_text="\n\n".join(sentences),
        fact_ids=unique_used,
        caveats=caveats,
        suggested_questions=(
            "変更前の予測値と実測値を比較して",
            "変更した入力ごとの個別変化量を教えて",
            "目的変数の予測変化量の注意点を説明して",
        ),
    )
