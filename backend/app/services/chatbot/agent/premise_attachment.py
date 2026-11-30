"""Attach variable premises to the agent's messages without relying on retrieval."""

from __future__ import annotations

from collections.abc import Iterable, Mapping
import math
from typing import Any

from app.services.variable_premises import (
    DENOMINATOR_EFFECT_NOTE,
    DesirableDirection,
    VariablePremise,
    VariablePremiseCatalog,
    list_mentioned_variable_names,
)


def premise_to_fact(premise: VariablePremise) -> dict[str, str]:
    fact = {
        "変数": premise.column_name,
        "定義": premise.definition,
        "望ましい向き": premise.desirable_direction.value,
    }
    if premise.has_denominator_effect:
        fact["分母効果"] = DENOMINATOR_EFFECT_NOTE
    if premise.caution:
        fact["解釈上の注意"] = premise.caution
    return fact


def undefined_variable_to_fact(variable_name: str) -> dict[str, str]:
    return {
        "変数": variable_name,
        "望ましい向き": DesirableDirection.UNDETERMINED.value,
        "注記": "分析の前提に定義がない変数。良し悪しを推測しない。",
    }


class VariablePremiseAttacher:
    """Hands out each variable's premise once per answer, at its first mention."""

    def __init__(self, catalog: VariablePremiseCatalog, data_column_names: Iterable[str] = ()) -> None:
        self._catalog = catalog
        self._data_column_names = tuple(data_column_names)
        self._attached_names: set[str] = set()

    def collect_unattached_premises(self, text: str) -> list[dict[str, str]]:
        names = [
            name
            for name in list_mentioned_variable_names(text, self._data_column_names, self._catalog)
            if name not in self._attached_names
        ]
        self._attached_names.update(names)
        facts = []
        for name in names:
            premise = self._catalog.find(name)
            facts.append(premise_to_fact(premise) if premise else undefined_variable_to_fact(name))
        return facts


_DIRECTION_CONFLICT_NOTE = (
    "説明変数を望ましい向きへ動かすと、目的変数が望ましくない向きへ動く推定になっている。"
    "人口当たりの指標は人口が減ると値が増える逆因果や、疑似相関の可能性がある。"
    "この説明変数を望ましくない向きへ動かす施策は勧めない。"
)


# Impact and simulation tools report a feature's contribution as "coefficient"; the 4-quadrant
# tools report the same quantity as the y coordinate.
_CONTRIBUTION_KEYS = ("coefficient", "y")


def _iter_contribution_rows(value: Any):
    if isinstance(value, Mapping):
        if {"target", "feature"} <= value.keys() and any(key in value for key in _CONTRIBUTION_KEYS):
            yield value
        for child in value.values():
            yield from _iter_contribution_rows(child)
    elif isinstance(value, list):
        for child in value:
            yield from _iter_contribution_rows(child)


def list_direction_conflicts(tool_data: Any, catalog: VariablePremiseCatalog) -> list[dict[str, str]]:
    # gpt-4o-mini did not connect a negative hospital coefficient to reverse causality from the
    # premises and rules alone (manual check, Issue #139), so the conflict is computed here.
    conflicts: dict[tuple[str, str], dict[str, str]] = {}
    for row in _iter_contribution_rows(tool_data):
        target, feature = str(row["target"]), str(row["feature"])
        coefficient = next(row[key] for key in _CONTRIBUTION_KEYS if key in row)
        if not isinstance(coefficient, (int, float)) or not math.isfinite(coefficient):
            continue
        if catalog.is_contribution_against_direction(target, feature, float(coefficient)):
            conflicts.setdefault(
                (target, feature),
                {"目的変数": target, "説明変数": feature, "注記": _DIRECTION_CONFLICT_NOTE},
            )
    return list(conflicts.values())
