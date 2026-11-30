"""Presentation-only number formatting for grounded answers."""

from __future__ import annotations

from decimal import Decimal, ROUND_HALF_UP
from itertools import combinations
from collections.abc import Mapping, Sequence


_DECIMALS_BY_ROLE = {
    "requested_change": 2,
    "requested_change_deviation": 1,
    "value_before": 2,
    "value_after": 2,
    "prediction_delta": 3,
    "total_delta": 3,
    "before_predicted": 3,
    "before_actual": 3,
    "after": 3,
    "ratio": 3,
    "rate_percent": 2,
    "deviation_score": 1,
    "rank": 0,
}
_CHANGE_ROLES = frozenset({"prediction_delta", "total_delta"})


def format_display_number(
    value: float,
    *,
    role: str,
    with_sign: bool = False,
    extra_digits: int = 0,
) -> str:
    """Round for display only; stored values and calculations remain untouched."""

    decimals = _DECIMALS_BY_ROLE[role] + extra_digits
    number = Decimal(repr(float(value)))
    quantized = number.quantize(Decimal(1).scaleb(-decimals), rounding=ROUND_HALF_UP)
    if quantized == 0 and number != 0:
        sign = "-" if number < 0 else ("+" if with_sign else "")
        threshold = format(Decimal(1).scaleb(-decimals), "f")
        return f"{sign}{threshold}未満"
    if quantized == 0:
        return "0"
    rendered = format(quantized, "f").rstrip("0").rstrip(".") or "0"
    if with_sign and quantized > 0:
        return f"+{rendered}"
    return rendered


def resolve_display_digits(
    values_by_role: Mapping[str, float | Sequence[float]],
) -> Mapping[str, int]:
    """Increase precision only for different values that currently collide."""

    extra = {role: 0 for role in values_by_role}
    role_values = tuple(
        (role, float(value))
        for role, raw_values in values_by_role.items()
        for value in (
            raw_values
            if isinstance(raw_values, Sequence) and not isinstance(raw_values, (str, bytes))
            else (raw_values,)
        )
    )
    for _ in range(2):
        colliding: set[str] = set()
        for (left_role, left), (right_role, right) in combinations(role_values, 2):
            if left == right:
                continue
            left_text = format_display_number(left, role=left_role, extra_digits=extra[left_role])
            right_text = format_display_number(right, role=right_role, extra_digits=extra[right_role])
            if left_text == right_text:
                colliding.update((left_role, right_role))
        if not colliding:
            break
        for role in colliding:
            extra[role] += 1
    return extra


def display_role_for_change(mode: object) -> str:
    return "requested_change_deviation" if mode == "deviation" else "requested_change"


def role_uses_sign(role: str) -> bool:
    return role in _CHANGE_ROLES
