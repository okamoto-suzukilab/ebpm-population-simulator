"""Execute validated operation plans through explicitly registered handlers."""

from __future__ import annotations

import copy
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from types import MappingProxyType
from typing import Any, TypeAlias

from app.services.chatbot.planner.capabilities import (
    CapabilityRegistry,
    CapabilitySpec,
    DEFAULT_CAPABILITY_REGISTRY,
)
from app.services.chatbot.planner.models import OperationPlan
from app.services.chatbot.planner.validation import (
    PlanValidationError,
    validate_operation_plan,
)


CapabilityRecord: TypeAlias = Mapping[str, Any]
CapabilityOutput: TypeAlias = CapabilityRecord | Sequence[CapabilityRecord]
CapabilityHandler: TypeAlias = Callable[[Mapping[str, object]], CapabilityOutput]


@dataclass(frozen=True, slots=True)
class CapabilityExecution:
    """One capability result with the exact arguments used for execution."""

    capability_name: str
    arguments: Mapping[str, object]
    records: tuple[Mapping[str, Any], ...]
    limitations: tuple[str, ...]


@dataclass(frozen=True, slots=True)
class OperationPlanExecution:
    """Deterministically ordered results produced by one operation plan."""

    capabilities: tuple[CapabilityExecution, ...]


class PlanExecutionError(ValueError):
    """A bounded execution failure that identifies its stage and capability."""

    def __init__(
        self,
        code: str,
        detail: str,
        *,
        capability_name: str | None = None,
        validation_errors: tuple[PlanValidationError, ...] = (),
    ) -> None:
        super().__init__(detail)
        self.code = code
        self.detail = detail
        self.capability_name = capability_name
        self.validation_errors = validation_errors


def _normalise_records(
    capability: CapabilitySpec,
    output: CapabilityOutput,
) -> tuple[Mapping[str, Any], ...]:
    raw_records: tuple[CapabilityRecord, ...]
    if isinstance(output, Mapping):
        raw_records = (output,)
    elif isinstance(output, Sequence) and not isinstance(output, (str, bytes)):
        raw_records = tuple(output)
    else:
        raise PlanExecutionError(
            "invalid_capability_output",
            f"{capability.name} must return a mapping or a sequence of mappings",
            capability_name=capability.name,
        )

    expected_fields = set(capability.output_fields)
    records: list[Mapping[str, Any]] = []
    for record in raw_records:
        if not isinstance(record, Mapping):
            raise PlanExecutionError(
                "invalid_capability_output",
                f"{capability.name} returned a non-mapping record",
                capability_name=capability.name,
            )
        actual_fields = set(record)
        if actual_fields != expected_fields:
            missing = sorted(expected_fields - actual_fields)
            unexpected = sorted(actual_fields - expected_fields)
            raise PlanExecutionError(
                "invalid_output_fields",
                f"{capability.name} output fields differ; missing={missing}, unexpected={unexpected}",
                capability_name=capability.name,
            )
        records.append(MappingProxyType(copy.deepcopy(dict(record))))
    return tuple(records)


def execute_operation_plan(
    plan: OperationPlan,
    handlers: Mapping[str, CapabilityHandler],
    registry: CapabilityRegistry = DEFAULT_CAPABILITY_REGISTRY,
) -> OperationPlanExecution:
    """Validate and execute only the capabilities selected by the registry.

    Handlers must be read-only. All handler availability and argument binding is
    checked before the first handler is called so configuration errors cannot
    cause partial execution.
    """

    validation = validate_operation_plan(plan, registry)
    if not validation.valid:
        raise PlanExecutionError(
            "invalid_plan",
            "operation plan validation failed",
            validation_errors=validation.errors,
        )

    invocations: list[tuple[CapabilitySpec, CapabilityHandler, Mapping[str, object]]] = []
    for validated_invocation in validation.invocations:
        capability_name = validated_invocation.capability_name
        capability = registry.get(capability_name)
        if capability is None:
            raise PlanExecutionError(
                "unknown_capability",
                f"capability is not registered: {capability_name}",
                capability_name=capability_name,
            )
        handler = handlers.get(capability_name)
        if handler is None or not callable(handler):
            raise PlanExecutionError(
                "missing_handler",
                f"handler is not configured: {capability_name}",
                capability_name=capability_name,
            )
        arguments = validated_invocation.arguments
        missing = tuple(
            name
            for name in capability.required_arguments
            if name not in arguments
        )
        if missing:
            raise PlanExecutionError(
                "missing_required_arguments",
                f"{capability_name} requires: {', '.join(missing)}",
                capability_name=capability_name,
            )
        invocations.append((capability, handler, arguments))

    executions: list[CapabilityExecution] = []
    for capability, handler, arguments in invocations:
        try:
            output = handler(arguments)
        except PlanExecutionError:
            raise
        except Exception as exc:
            raise PlanExecutionError(
                "capability_failed",
                f"{capability.name} failed",
                capability_name=capability.name,
            ) from exc
        executions.append(
            CapabilityExecution(
                capability_name=capability.name,
                arguments=arguments,
                records=_normalise_records(capability, output),
                limitations=capability.limitations,
            )
        )
    return OperationPlanExecution(tuple(executions))
