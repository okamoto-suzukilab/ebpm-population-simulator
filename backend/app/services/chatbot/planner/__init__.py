"""Structured planning primitives for the analysis chatbot."""

from app.services.chatbot.planner.capabilities import (
    CapabilityRegistry,
    CapabilitySpec,
    DEFAULT_CAPABILITY_REGISTRY,
)
from app.services.chatbot.planner.execution import (
    CapabilityExecution,
    CapabilityHandler,
    OperationPlanExecution,
    PlanExecutionError,
    execute_operation_plan,
)
from app.services.chatbot.planner.models import (
    KnowledgeType,
    Operation,
    OperationAction,
    OperationPlan,
    PlannerScreen,
)
from app.services.chatbot.planner.impact_capabilities import build_impact_capability_handlers
from app.services.chatbot.planner.pca_capabilities import build_pca_capability_handlers
from app.services.chatbot.planner.simulation_capabilities import build_simulation_capability_handlers
from app.services.chatbot.planner.overview_capabilities import build_overview_capability_handlers
from app.services.chatbot.planner.validation import (
    PlanValidationError,
    PlanValidationResult,
    validate_operation_plan,
)

__all__ = [
    "CapabilityRegistry",
    "CapabilitySpec",
    "CapabilityExecution",
    "CapabilityHandler",
    "DEFAULT_CAPABILITY_REGISTRY",
    "KnowledgeType",
    "Operation",
    "OperationAction",
    "OperationPlan",
    "OperationPlanExecution",
    "PlanExecutionError",
    "PlanValidationError",
    "PlanValidationResult",
    "PlannerScreen",
    "build_pca_capability_handlers",
    "build_impact_capability_handlers",
    "build_simulation_capability_handlers",
    "build_overview_capability_handlers",
    "execute_operation_plan",
    "validate_operation_plan",
]
