"""Deterministic validation for model-proposed operation plans."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from types import MappingProxyType

from app.services.chatbot.planner.capabilities import (
    CapabilityRegistry,
    CapabilitySpec,
    DEFAULT_CAPABILITY_REGISTRY,
)
from app.services.chatbot.planner.models import Operation, OperationAction, OperationPlan, PlannerScreen


@dataclass(frozen=True, slots=True)
class PlanValidationError:
    code: str
    operation_index: int | None
    detail: str


@dataclass(frozen=True, slots=True)
class ValidatedCapabilityInvocation:
    """One execution target with arguments bound from its relevant operations."""

    capability_name: str
    arguments: Mapping[str, object]


@dataclass(frozen=True, slots=True)
class PlanValidationResult:
    """Validation errors and capability invocations ready for execution."""

    errors: tuple[PlanValidationError, ...]
    invocations: tuple[ValidatedCapabilityInvocation, ...]

    @property
    def valid(self) -> bool:
        return not self.errors

    @property
    def capability_names(self) -> tuple[str, ...]:
        """Backward-compatible ordered names of the validated execution targets."""

        if self.errors:
            return ()
        return tuple(item.capability_name for item in self.invocations)


def _operation_errors(plan: OperationPlan, index: int) -> list[PlanValidationError]:
    operation = plan.operations[index]
    errors: list[PlanValidationError] = []
    if operation.action == OperationAction.SELECT:
        if not operation.object or not operation.values:
            errors.append(
                PlanValidationError("select_requires_object_and_values", index, "select requires object and values")
            )
        if operation.object == "pca_component":
            invalid = [value for value in operation.values if not isinstance(value, int) or value < 1]
            if invalid:
                errors.append(
                    PlanValidationError("invalid_component", index, "PCA components must be positive integers")
                )
    elif operation.action == OperationAction.RANK:
        if not operation.metric or operation.limit is None:
            errors.append(PlanValidationError("rank_requires_metric_and_limit", index, "rank requires metric and limit"))
    elif operation.action == OperationAction.COMPARE and len(operation.values) < 2:
        errors.append(PlanValidationError("compare_requires_two_values", index, "compare requires two or more values"))
    elif operation.action == OperationAction.EXPLAIN and not operation.aspects:
        errors.append(PlanValidationError("explain_requires_aspects", index, "explain requires aspects"))
    elif operation.action == OperationAction.INTERSECT and not operation.key:
        errors.append(PlanValidationError("intersect_requires_key", index, "intersect requires key"))
    return errors


def _argument_name_for_object(object_name: str) -> str:
    """Map a planner object to its argument name using the existing public convention."""

    return object_name.removeprefix("pca_")


def _selected_operation_indexes(plan: OperationPlan) -> tuple[int, ...]:
    return tuple(
        index
        for index, operation in enumerate(plan.operations)
        if operation.action is OperationAction.SELECT and operation.object and operation.values
    )


def _target_matches(
    operation: Operation,
    capability: CapabilitySpec,
    selected_objects: frozenset[str],
) -> bool:
    if operation.action not in capability.actions:
        return False
    if operation.object is not None and operation.object not in capability.accepted_objects:
        return False
    if operation.metric is not None and operation.metric not in capability.accepted_metrics:
        return False
    if operation.aspects and not set(operation.aspects).issubset(capability.accepted_aspects):
        return False
    if (
        operation.object is None
        and selected_objects
        and capability.accepted_objects
        and selected_objects.isdisjoint(capability.accepted_objects)
    ):
        return False
    return True


def _value_for_select(operation: Operation) -> object:
    return operation.values[0] if len(operation.values) == 1 else tuple(operation.values)


def _bind_capability_arguments(
    plan: OperationPlan,
    capability: CapabilitySpec,
    target_indexes: set[int],
) -> tuple[Mapping[str, object], tuple[PlanValidationError, ...]]:
    """Bind only arguments relevant to one capability and its target operations."""

    sources: dict[str, list[tuple[int | None, object]]] = {}
    if plan.region is not None:
        sources.setdefault("region", []).append((None, plan.region))

    for index, operation in enumerate(plan.operations):
        if (
            operation.action is OperationAction.SELECT
            and operation.object
            and operation.values
            and operation.object in capability.accepted_objects
        ):
            name = _argument_name_for_object(operation.object)
            sources.setdefault(name, []).append((index, _value_for_select(operation)))
        if index not in target_indexes:
            continue
        if operation.metric is not None:
            sources.setdefault("metric", []).append((index, operation.metric))
        if operation.limit is not None:
            sources.setdefault("limit", []).append((index, operation.limit))
        if operation.aspects:
            sources.setdefault("aspects", []).append((index, tuple(operation.aspects)))
        if operation.key is not None:
            sources.setdefault("key", []).append((index, operation.key))

    arguments: dict[str, object] = {}
    errors: list[PlanValidationError] = []
    for name in capability.required_arguments + capability.optional_arguments:
        values = sources.get(name, [])
        if not values:
            if name in capability.required_arguments:
                errors.append(
                    PlanValidationError(
                        "missing_required_arguments",
                        min(target_indexes) if target_indexes else None,
                        f"{capability.name} requires: {name}",
                    )
                )
            continue
        if name == "aspects":
            combined = tuple(
                dict.fromkeys(
                    aspect
                    for _index, value in values
                    for aspect in (value if isinstance(value, tuple) else (value,))
                )
            )
            arguments[name] = combined
            continue
        first_value = values[0][1]
        if any(value != first_value for _index, value in values[1:]):
            errors.append(
                PlanValidationError(
                    "conflicting_argument",
                    next((index for index, value in values[1:] if value != first_value), None),
                    f"conflicting values were provided for {name}",
                )
            )
            continue
        arguments[name] = first_value
    return MappingProxyType(arguments), tuple(errors)


def _select_execution_targets(
    plan: OperationPlan,
    registry: CapabilityRegistry,
) -> tuple[tuple[ValidatedCapabilityInvocation, ...], tuple[PlanValidationError, ...]]:
    """Cover every requested operation and bind each selected capability separately."""

    screen_capabilities = registry.for_screen(plan.screen)
    selected_indexes = _selected_operation_indexes(plan)
    selected_objects = frozenset(
        plan.operations[index].object
        for index in selected_indexes
        if plan.operations[index].object is not None
    )
    target_indexes_by_name: dict[str, set[int]] = {}
    errors: list[PlanValidationError] = []
    consumed_select_indexes: set[int] = set()

    non_select_indexes = tuple(
        index
        for index, operation in enumerate(plan.operations)
        if operation.action is not OperationAction.SELECT
    )
    for index in non_select_indexes:
        operation = plan.operations[index]
        if not registry.supporting(plan.screen, operation.action):
            continue
        candidates = tuple(
            capability
            for capability in screen_capabilities
            if _target_matches(operation, capability, selected_objects)
        )
        if not candidates:
            errors.append(
                PlanValidationError(
                    "no_matching_capability",
                    index,
                    f"no capability matches {operation.action} for {plan.screen}",
                )
            )
            continue
        executable: list[CapabilitySpec] = []
        candidate_errors: list[PlanValidationError] = []
        for capability in candidates:
            _arguments, binding_errors = _bind_capability_arguments(plan, capability, {index})
            if binding_errors:
                candidate_errors.extend(binding_errors)
            else:
                executable.append(capability)
        if not executable:
            errors.extend(candidate_errors)
            continue
        for capability in executable:
            target_indexes_by_name.setdefault(capability.name, set()).add(index)
            bound_arguments = set(capability.required_arguments + capability.optional_arguments)
            for select_index in selected_indexes:
                selected = plan.operations[select_index]
                assert selected.object is not None
                if (
                    selected.object in capability.accepted_objects
                    and _argument_name_for_object(selected.object) in bound_arguments
                ):
                    consumed_select_indexes.add(select_index)

    for index in selected_indexes:
        if index in consumed_select_indexes:
            continue
        operation = plan.operations[index]
        if not registry.supporting(plan.screen, operation.action):
            continue
        candidates = tuple(
            capability
            for capability in screen_capabilities
            if _target_matches(operation, capability, selected_objects)
        )
        if not candidates:
            errors.append(
                PlanValidationError(
                    "no_matching_capability",
                    index,
                    f"no capability matches {operation.action} for {plan.screen}",
                )
            )
            continue
        executable: list[CapabilitySpec] = []
        candidate_errors: list[PlanValidationError] = []
        for capability in candidates:
            _arguments, binding_errors = _bind_capability_arguments(plan, capability, {index})
            if binding_errors:
                candidate_errors.extend(binding_errors)
            else:
                executable.append(capability)
        if not executable:
            errors.extend(candidate_errors)
            continue
        for capability in executable:
            target_indexes_by_name.setdefault(capability.name, set()).add(index)

    invocations: list[ValidatedCapabilityInvocation] = []
    for capability in screen_capabilities:
        target_indexes = target_indexes_by_name.get(capability.name)
        if not target_indexes:
            continue
        arguments, binding_errors = _bind_capability_arguments(plan, capability, target_indexes)
        if binding_errors:
            errors.extend(binding_errors)
            continue
        invocations.append(ValidatedCapabilityInvocation(capability.name, arguments))
    return tuple(invocations), tuple(errors)


def validate_operation_plan(
    plan: OperationPlan,
    registry: CapabilityRegistry = DEFAULT_CAPABILITY_REGISTRY,
) -> PlanValidationResult:
    """Return all deterministic plan errors without executing any capability."""

    errors: list[PlanValidationError] = []
    selected_components = tuple(
        value
        for operation in plan.operations
        if operation.action == OperationAction.SELECT and operation.object == "pca_component"
        for value in operation.values
    )
    for index, operation in enumerate(plan.operations):
        errors.extend(_operation_errors(plan, index))
        supporting = registry.supporting(plan.screen, operation.action)
        if not supporting:
            errors.append(
                PlanValidationError(
                    "unsupported_operation",
                    index,
                    f"{operation.action} is not supported for {plan.screen}",
                )
            )
            continue
        if operation.action == OperationAction.SELECT and operation.object:
            accepted_objects = set().union(*(item.accepted_objects for item in supporting))
            if operation.object not in accepted_objects:
                errors.append(
                    PlanValidationError(
                        "unsupported_object",
                        index,
                        f"{operation.object} is not supported for {plan.screen}",
                    )
                )
        if operation.action == OperationAction.RANK and operation.metric:
            accepted_metrics = set().union(*(item.accepted_metrics for item in supporting))
            if operation.metric not in accepted_metrics:
                errors.append(
                    PlanValidationError(
                        "unsupported_metric",
                        index,
                        f"{operation.metric} is not supported for {plan.screen}",
                    )
                )
            if plan.screen is PlannerScreen.PCA and len(selected_components) > 1:
                errors.append(
                    PlanValidationError(
                        "multi_component_rank_unsupported",
                        index,
                        "ranking multiple PCA components is not supported",
                    )
                )
        if operation.action == OperationAction.COMPARE and plan.screen is PlannerScreen.PCA:
            if len(selected_components) < 2:
                errors.append(
                    PlanValidationError(
                        "compare_requires_selected_components",
                        index,
                        "PCA comparison requires two or more selected components",
                    )
                )
            elif set(operation.values) != set(selected_components):
                errors.append(
                    PlanValidationError(
                        "compare_selection_mismatch",
                        index,
                        "compared PCA components must match the selected components",
                    )
                )
        if operation.action == OperationAction.EXPLAIN and operation.aspects:
            accepted_aspects = set().union(*(item.accepted_aspects for item in supporting))
            for aspect in operation.aspects:
                if aspect not in accepted_aspects:
                    errors.append(
                        PlanValidationError(
                            "unsupported_aspect",
                            index,
                            f"{aspect} is not supported for {plan.screen}",
                        )
                    )
    if len(plan.knowledge_types) != len(set(plan.knowledge_types)):
        errors.append(PlanValidationError("duplicate_knowledge_type", None, "knowledge types must be unique"))

    invocations, target_errors = _select_execution_targets(plan, registry)
    errors.extend(target_errors)
    if errors:
        invocations = ()
    return PlanValidationResult(tuple(errors), invocations)
