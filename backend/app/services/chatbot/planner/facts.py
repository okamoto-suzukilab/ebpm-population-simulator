"""Bounded, versioned facts derived from capability execution results."""

from __future__ import annotations

import hashlib
import json
import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from numbers import Integral, Real
from types import MappingProxyType
from typing import Any, TypeAlias

from app.services.chatbot.planner.execution import OperationPlanExecution


FactValue: TypeAlias = str | int | float | bool | None | tuple[Any, ...] | Mapping[str, Any]

MAX_FACTS = 100
MAX_FIELDS = 32
MAX_SEQUENCE_ITEMS = 20
MAX_LIMITATIONS = 10
MAX_TEXT_LENGTH = 1_000
MAX_NESTING_DEPTH = 3


class FactBuildError(ValueError):
    """A bounded capability result could not be converted into safe facts."""

    def __init__(self, code: str, detail: str) -> None:
        super().__init__(detail)
        self.code = code
        self.detail = detail


def _require_text(field_name: str, value: object) -> str:
    if not isinstance(value, str):
        raise FactBuildError("invalid_text", f"{field_name} must be a string")
    normalised = value.strip()
    if not normalised:
        raise FactBuildError("invalid_text", f"{field_name} must not be empty")
    if len(normalised) > MAX_TEXT_LENGTH:
        raise FactBuildError("value_too_large", f"{field_name} is too long")
    return normalised


def _normalise_value(value: object, *, path: str, depth: int = 0) -> FactValue:
    if value is None or isinstance(value, bool):
        return value
    if isinstance(value, str):
        if len(value) > MAX_TEXT_LENGTH:
            raise FactBuildError("value_too_large", f"{path} is too long")
        return value
    if isinstance(value, Integral):
        return int(value)
    if isinstance(value, Real):
        result = float(value)
        if not math.isfinite(result):
            raise FactBuildError("non_finite_value", f"{path} must be finite")
        return result
    if depth >= MAX_NESTING_DEPTH:
        raise FactBuildError("value_too_deep", f"{path} exceeds the nesting limit")
    if isinstance(value, Mapping):
        if len(value) > MAX_FIELDS:
            raise FactBuildError("value_too_large", f"{path} has too many fields")
        normalised: dict[str, FactValue] = {}
        for key, item in value.items():
            if not isinstance(key, str) or not key.strip():
                raise FactBuildError("invalid_field", f"{path} contains an invalid field name")
            if len(key) > MAX_TEXT_LENGTH:
                raise FactBuildError("value_too_large", f"{path} contains a field name that is too long")
            normalised[key] = _normalise_value(item, path=f"{path}.{key}", depth=depth + 1)
        return MappingProxyType(normalised)
    if isinstance(value, Sequence) and not isinstance(value, (str, bytes, bytearray)):
        if len(value) > MAX_SEQUENCE_ITEMS:
            raise FactBuildError("value_too_large", f"{path} has too many items")
        return tuple(
            _normalise_value(item, path=f"{path}[{index}]", depth=depth + 1)
            for index, item in enumerate(value)
        )
    raise FactBuildError("unsupported_value", f"{path} is not JSON-compatible")


def _to_json_value(value: FactValue) -> object:
    if isinstance(value, Mapping):
        return {key: _to_json_value(item) for key, item in value.items()}
    if isinstance(value, tuple):
        return [_to_json_value(item) for item in value]
    return value


def _fact_id(
    *,
    context_version: str,
    capability_name: str,
    record_index: int,
    arguments: Mapping[str, FactValue],
    values: Mapping[str, FactValue],
) -> str:
    payload = {
        "context_version": context_version,
        "capability_name": capability_name,
        "record_index": record_index,
        "arguments": _to_json_value(arguments),
        "values": _to_json_value(values),
    }
    canonical = json.dumps(payload, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    if capability_name == "get_pca_interpretation_guidance":
        namespace = "pca-method"
    elif capability_name.startswith("get_simulation_"):
        namespace = "simulation"
    elif capability_name.startswith("get_twodmap_"):
        namespace = "twodmap"
    elif capability_name.startswith("get_impact_"):
        namespace = "impact"
    elif capability_name.startswith("get_pca_"):
        namespace = "pca"
    elif capability_name.startswith("get_overview_"):
        namespace = "overview"
    elif capability_name.startswith("get_summary_"):
        namespace = "summary"
    else:
        namespace = "capability"
    return f"{namespace}:{hashlib.sha256(canonical.encode('utf-8')).hexdigest()[:20]}"


@dataclass(frozen=True, slots=True)
class CapabilityFact:
    """One immutable capability record that an answer claim may cite."""

    fact_id: str
    context_version: str
    capability_name: str
    record_index: int
    arguments: Mapping[str, FactValue]
    values: Mapping[str, FactValue]
    limitations: tuple[str, ...]

    def __post_init__(self) -> None:
        fact_id = _require_text("fact_id", self.fact_id)
        version = _require_text("context_version", self.context_version)
        capability_name = _require_text("capability_name", self.capability_name)
        if (
            not isinstance(self.record_index, int)
            or isinstance(self.record_index, bool)
            or self.record_index < 0
        ):
            raise FactBuildError("invalid_record_index", "record_index must be a non-negative integer")
        arguments = _normalise_value(dict(self.arguments), path="arguments")
        values = _normalise_value(dict(self.values), path="values")
        assert isinstance(arguments, Mapping)
        assert isinstance(values, Mapping)
        if len(self.limitations) > MAX_LIMITATIONS:
            raise FactBuildError("value_too_large", "fact has too many limitations")
        limitations = tuple(
            _require_text("limitation", limitation) for limitation in self.limitations
        )
        object.__setattr__(self, "fact_id", fact_id)
        object.__setattr__(self, "context_version", version)
        object.__setattr__(self, "capability_name", capability_name)
        object.__setattr__(self, "arguments", arguments)
        object.__setattr__(self, "values", values)
        object.__setattr__(self, "limitations", limitations)

    def to_dict(self) -> dict[str, object]:
        return {
            "fact_id": self.fact_id,
            "context_version": self.context_version,
            "capability_name": self.capability_name,
            "record_index": self.record_index,
            "arguments": _to_json_value(self.arguments),
            "values": _to_json_value(self.values),
            "limitations": list(self.limitations),
        }


@dataclass(frozen=True, slots=True)
class CapabilityFactPack:
    """A bounded collection of facts produced from one analysis snapshot."""

    context_version: str
    facts: tuple[CapabilityFact, ...]

    def __post_init__(self) -> None:
        version = _require_text("context_version", self.context_version)
        facts = tuple(self.facts)
        if len(facts) > MAX_FACTS:
            raise FactBuildError("too_many_facts", f"fact count exceeds {MAX_FACTS}")
        if any(fact.context_version != version for fact in facts):
            raise FactBuildError("context_mismatch", "all facts must use the pack context_version")
        ids = [fact.fact_id for fact in facts]
        if len(ids) != len(set(ids)):
            raise FactBuildError("duplicate_fact_id", "fact IDs must be unique")
        object.__setattr__(self, "context_version", version)
        object.__setattr__(self, "facts", facts)

    def to_dict(self) -> dict[str, object]:
        return {
            "context_version": self.context_version,
            "facts": [fact.to_dict() for fact in self.facts],
        }


def build_capability_fact_pack(
    execution: OperationPlanExecution,
    *,
    context_version: str,
    max_facts: int = MAX_FACTS,
) -> CapabilityFactPack:
    """Convert capability records into deterministic, JSON-safe facts.

    The conversion rejects oversized or unsupported values instead of silently
    truncating evidence that a later claim might rely on.
    """

    version = _require_text("context_version", context_version)
    if not isinstance(max_facts, int) or isinstance(max_facts, bool) or not 1 <= max_facts <= MAX_FACTS:
        raise FactBuildError("invalid_limit", f"max_facts must be between 1 and {MAX_FACTS}")

    facts: list[CapabilityFact] = []
    for capability in execution.capabilities:
        capability_name = _require_text("capability_name", capability.capability_name)
        arguments_value = _normalise_value(dict(capability.arguments), path="arguments")
        assert isinstance(arguments_value, Mapping)
        if len(capability.limitations) > MAX_LIMITATIONS:
            raise FactBuildError("value_too_large", "capability has too many limitations")
        limitations = tuple(
            _require_text("limitation", limitation) for limitation in capability.limitations
        )
        for record_index, record in enumerate(capability.records):
            if len(facts) >= max_facts:
                raise FactBuildError("too_many_facts", f"fact count exceeds {max_facts}")
            values_value = _normalise_value(dict(record), path="values")
            assert isinstance(values_value, Mapping)
            fact_id = _fact_id(
                context_version=version,
                capability_name=capability_name,
                record_index=record_index,
                arguments=arguments_value,
                values=values_value,
            )
            facts.append(
                CapabilityFact(
                    fact_id=fact_id,
                    context_version=version,
                    capability_name=capability_name,
                    record_index=record_index,
                    arguments=arguments_value,
                    values=values_value,
                    limitations=limitations,
                )
            )
    return CapabilityFactPack(context_version=version, facts=tuple(facts))
