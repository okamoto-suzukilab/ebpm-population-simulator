"""Validated, immutable models returned by the question-planning stage."""

from __future__ import annotations

from enum import StrEnum

from pydantic import BaseModel, ConfigDict, Field


class PlannerScreen(StrEnum):
    OVERVIEW = "overview"
    PCA = "pca"
    IMPACT = "impact"
    TWODMAP = "twodmap"
    SIMULATION = "simulation"
    SUMMARY = "summary"


class OperationAction(StrEnum):
    SELECT = "select"
    FILTER = "filter"
    RANK = "rank"
    COMPARE = "compare"
    AGGREGATE = "aggregate"
    INTERSECT = "intersect"
    EXPLAIN = "explain"
    SUMMARIZE = "summarize"
    RECOMMEND_NEXT = "recommend_next"
    CLARIFY = "clarify"


class KnowledgeType(StrEnum):
    SCREEN_SPEC = "screen_spec"
    MANUAL = "manual"
    DATA_DICTIONARY = "data_dictionary"
    ANALYSIS_METHOD = "analysis_method"
    ANALYSIS_RESULT = "analysis_result"
    INTERPRETATION_RULE = "interpretation_rule"
    TROUBLESHOOTING = "troubleshooting"
    POLICY_CASE = "policy_case"


class Operation(BaseModel):
    """One composable operation proposed by the question planner."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    action: OperationAction
    object: str | None = None
    values: tuple[str | int, ...] = ()
    metric: str | None = None
    limit: int | None = Field(default=None, ge=1, le=50)
    aspects: tuple[str, ...] = ()
    key: str | None = None


class OperationPlan(BaseModel):
    """A bounded plan assembled from a user's natural-language question."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    screen: PlannerScreen
    region: str | None = None
    operations: tuple[Operation, ...] = Field(min_length=1, max_length=10)
    knowledge_types: tuple[KnowledgeType, ...] = Field(default=(), max_length=8)
