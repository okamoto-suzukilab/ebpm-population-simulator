"""Pure data types for analysis evidence supplied to the chatbot."""

from __future__ import annotations

import math
from dataclasses import dataclass
from numbers import Integral, Real
from typing import TypeAlias


EvidenceValue: TypeAlias = str | int | float | bool | None
ANALYSIS_STATES = frozenset({"ready", "missing", "not_applicable"})


def _require_text(field_name: str, value: str) -> str:
    if not isinstance(value, str):
        raise TypeError(f"{field_name} must be a string")
    if not value.strip():
        raise ValueError(f"{field_name} must not be empty")
    return value


def _normalise_value(value: object) -> EvidenceValue:
    """Return a JSON-native scalar, rejecting ambiguous or unsafe values."""

    if value is None or isinstance(value, (str, bool)):
        return value
    if isinstance(value, Integral):
        return int(value)
    if isinstance(value, Real):
        normalised = float(value)
        if not math.isfinite(normalised):
            raise ValueError("value must be finite; NaN and Infinity are not valid evidence")
        return normalised
    raise TypeError("value must be a JSON scalar (string, number, boolean, or null)")


@dataclass(frozen=True, slots=True)
class AnalysisEvidence:
    """A single, versioned fact that can safely be passed to an LLM.

    The object is immutable and normalises numeric values to Python built-ins so
    :meth:`to_dict` always returns data accepted by the standard JSON encoder.
    """

    region: str
    target: str
    metric: str
    value: EvidenceValue
    unit: str
    provenance: str
    interpretation_limit: str
    context_version: str

    def __post_init__(self) -> None:
        for field_name in (
            "region",
            "target",
            "metric",
            "unit",
            "provenance",
            "interpretation_limit",
            "context_version",
        ):
            object.__setattr__(self, field_name, _require_text(field_name, getattr(self, field_name)))
        object.__setattr__(self, "value", _normalise_value(self.value))

    def to_dict(self) -> dict[str, EvidenceValue]:
        """Return a fresh JSON-serialisable representation of this evidence."""

        return {
            "region": self.region,
            "target": self.target,
            "metric": self.metric,
            "value": self.value,
            "unit": self.unit,
            "provenance": self.provenance,
            "interpretation_limit": self.interpretation_limit,
            "context_version": self.context_version,
        }


@dataclass(frozen=True, slots=True)
class AnalysisEvidencePack:
    """A bounded snapshot of analysis facts for one screen and region."""

    context_version: str
    region: str
    screen: str
    analysis_state: tuple[tuple[str, str], ...]
    facts: tuple[AnalysisEvidence, ...]

    def __post_init__(self) -> None:
        for field_name in ("context_version", "region", "screen"):
            object.__setattr__(self, field_name, _require_text(field_name, getattr(self, field_name)))

        states = tuple(self.analysis_state)
        names = [name for name, _ in states]
        if len(names) != len(set(names)):
            raise ValueError("analysis_state names must be unique")
        for name, status in states:
            _require_text("analysis_state name", name)
            if status not in ANALYSIS_STATES:
                raise ValueError(f"unsupported analysis state: {status}")

        facts = tuple(self.facts)
        if any(fact.context_version != self.context_version for fact in facts):
            raise ValueError("all facts must use the pack context_version")
        if any(fact.region != self.region for fact in facts):
            raise ValueError("all facts must use the pack region")
        object.__setattr__(self, "analysis_state", states)
        object.__setattr__(self, "facts", facts)

    def to_dict(self) -> dict:
        return {
            "context_version": self.context_version,
            "region": self.region,
            "screen": self.screen,
            "analysis_state": dict(self.analysis_state),
            "facts": [fact.to_dict() for fact in self.facts],
        }
