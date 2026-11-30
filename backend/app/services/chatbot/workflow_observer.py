"""Fail-open observation boundary for development-only workflow tracing."""

from __future__ import annotations

import os
import re
from collections.abc import Callable, Mapping, Sequence
from dataclasses import fields, is_dataclass
from pathlib import Path
from typing import Any, Protocol, TypeVar

from pydantic import BaseModel


T = TypeVar("T")

_TRUE_VALUES = frozenset({"1", "true", "yes", "on"})
_SENSITIVE_KEYS = frozenset(
    {
        "api_key",
        "authorization",
        "cookie",
        "password",
        "credential",
        "credentials",
        "secret",
        "access_token",
        "refresh_token",
        "session_token",
    }
)
_SECRET_VALUE_PATTERNS = (
    re.compile(r"\bsk-[A-Za-z0-9_-]{12,}\b"),
    re.compile(r"(?i)\bBearer\s+[A-Za-z0-9._~+/=-]{8,}"),
)
_REDACTED = "[REDACTED]"
_MAX_DEPTH = 8
_MAX_ITEMS = 200
_MAX_TEXT_LENGTH = 50_000


class WorkflowObserver(Protocol):
    """Observe a callable exactly once without owning workflow behaviour."""

    def observe(
        self,
        name: str,
        *,
        span_type: str,
        inputs: object,
        operation: Callable[[], T],
        attributes: Mapping[str, object] | None = None,
    ) -> T: ...


class NoopWorkflowObserver:
    """Default observer used when tracing is disabled or unavailable."""

    def observe(
        self,
        name: str,
        *,
        span_type: str,
        inputs: object,
        operation: Callable[[], T],
        attributes: Mapping[str, object] | None = None,
    ) -> T:
        del name, span_type, inputs, attributes
        return operation()


NOOP_WORKFLOW_OBSERVER = NoopWorkflowObserver()


def _redact_text(value: str) -> str:
    redacted = value
    for pattern in _SECRET_VALUE_PATTERNS:
        redacted = pattern.sub(_REDACTED, redacted)
    return redacted[:_MAX_TEXT_LENGTH]


def _is_sensitive_key(value: str) -> bool:
    normalised = value.strip().lower().replace("-", "_")
    return normalised in _SENSITIVE_KEYS or normalised.endswith("_api_key")


def safe_trace_value(value: object, *, _depth: int = 0) -> object:
    """Convert workflow values to bounded JSON-like data and remove credentials."""

    if _depth >= _MAX_DEPTH:
        return "[MAX_DEPTH]"
    if value is None or isinstance(value, (bool, int, float)):
        return value
    if isinstance(value, str):
        return _redact_text(value)
    if isinstance(value, bytes):
        return "[BYTES]"
    if isinstance(value, BaseModel):
        return safe_trace_value(value.model_dump(mode="json"), _depth=_depth + 1)
    if value.__class__.__name__ == "AnalysisSnapshot":
        return {
            "pca_result": safe_trace_value(
                getattr(value, "pca_result", None),
                _depth=_depth + 1,
            ),
            "pca_components_count": getattr(value, "pca_components_count", None),
            "pca_labels": safe_trace_value(getattr(value, "pca_labels", {}), _depth=_depth + 1),
            "impact_result": safe_trace_value(
                getattr(value, "impact_result", None),
                _depth=_depth + 1,
            ),
            "dataframe": "[OMITTED_DATAFRAME]",
            "cause_dataframe": "[OMITTED_DATAFRAME]",
        }
    if is_dataclass(value):
        return {
            item.name: safe_trace_value(getattr(value, item.name), _depth=_depth + 1)
            for item in fields(value)
            if not _is_sensitive_key(item.name)
        }
    if isinstance(value, Mapping):
        result: dict[str, object] = {}
        for index, (raw_key, item) in enumerate(value.items()):
            if index >= _MAX_ITEMS:
                result["[TRUNCATED]"] = len(value) - _MAX_ITEMS
                break
            key = str(raw_key)
            result[key] = (
                _REDACTED
                if _is_sensitive_key(key)
                else safe_trace_value(item, _depth=_depth + 1)
            )
        return result
    if isinstance(value, Sequence):
        result = []
        for index, item in enumerate(value):
            if index >= _MAX_ITEMS:
                break
            result.append(safe_trace_value(item, _depth=_depth + 1))
        return result
    return _redact_text(str(value))


def _enabled(environ: Mapping[str, str], key: str) -> bool:
    return environ.get(key, "").strip().lower() in _TRUE_VALUES


def tracing_configuration_allows_content(environ: Mapping[str, str]) -> bool:
    """Require explicit tracing, content capture, destination, and production approval."""

    if not tracing_configuration_allows_metrics(environ):
        return False
    if environ.get("LLMOPS_ENVIRONMENT", "development").strip().lower() == "demo":
        return False
    if not _enabled(environ, "LLMOPS_CAPTURE_CONTENT"):
        return False
    return True


def tracing_configuration_allows_metrics(environ: Mapping[str, str]) -> bool:
    """Allow scalar trace attributes without allowing question or answer content."""

    if not _enabled(environ, "LLMOPS_TRACING_ENABLED"):
        return False
    if not environ.get("MLFLOW_TRACKING_URI", "").strip():
        return False
    environment = environ.get("LLMOPS_ENVIRONMENT", "development").strip().lower()
    if environment in {"production", "prod"}:
        return bool(environ.get("LLMOPS_PRODUCTION_CAPTURE_APPROVAL", "").strip())
    return environment in {"development", "dev", "test", "testing", "demo"}


class MlflowWorkflowObserver:
    """MLflow implementation whose instrumentation failures are always ignored."""

    def __init__(self, *, tracking_uri: str, experiment_name: str, capture_content: bool = True) -> None:
        self._tracking_uri = tracking_uri
        self._experiment_name = experiment_name
        self._available = True
        self._initialized = False
        self._capture_content = capture_content

    def _set_experiment(self, mlflow: Any) -> None:
        if self._initialized:
            return
        client = mlflow.MlflowClient(tracking_uri=self._tracking_uri)
        experiment = client.get_experiment_by_name(self._experiment_name)
        if experiment is None:
            artifact_location = None
            if self._tracking_uri.startswith("sqlite:///"):
                store_path = Path(self._tracking_uri.removeprefix("sqlite:///")).resolve()
                artifact_root = store_path.parent / "mlflow-trace-artifacts"
                artifact_root.mkdir(parents=True, exist_ok=True)
                artifact_location = artifact_root.as_uri()
            experiment_id = client.create_experiment(
                self._experiment_name,
                artifact_location=artifact_location,
            )
        else:
            experiment_id = experiment.experiment_id
        mlflow.set_experiment(experiment_id=experiment_id)
        self._initialized = True

    def observe(
        self,
        name: str,
        *,
        span_type: str,
        inputs: object,
        operation: Callable[[], T],
        attributes: Mapping[str, object] | None = None,
    ) -> T:
        if not self._available:
            return operation()
        span_context = None
        try:
            import mlflow

            mlflow.set_tracking_uri(self._tracking_uri)
            self._set_experiment(mlflow)
            span_context = mlflow.start_span(
                name=name,
                span_type=span_type,
                attributes=safe_trace_value(dict(attributes or {})),
            )
            span = span_context.__enter__()
            if self._capture_content:
                span.set_inputs(safe_trace_value(inputs))
        except Exception:
            self._available = False
            if span_context is not None:
                try:
                    span_context.__exit__(None, None, None)
                except Exception:
                    pass
            return operation()

        try:
            output = operation()
            try:
                span.set_attributes(safe_trace_value(dict(attributes or {})))
                if self._capture_content:
                    span.set_outputs(safe_trace_value(output))
            except Exception:
                pass
            return output
        except BaseException as exc:
            try:
                # Provider errors can contain submitted text. Metric-only traces
                # retain the exception type but never its message.
                detail = _redact_text(str(exc)) if self._capture_content else type(exc).__name__
                span.record_exception(RuntimeError(detail))
                span.set_status("ERROR")
            except Exception:
                pass
            raise
        finally:
            try:
                # The original exception is re-raised to the caller, but is not
                # passed to MLflow because provider errors can embed credentials.
                span_context.__exit__(None, None, None)
            except Exception:
                pass


def _mlflow_observer_from_environment(
    values: Mapping[str, str],
    *,
    allow_metrics_only: bool,
) -> WorkflowObserver:
    enabled = (
        tracing_configuration_allows_metrics(values)
        if allow_metrics_only
        else tracing_configuration_allows_content(values)
    )
    if not enabled:
        return NOOP_WORKFLOW_OBSERVER
    try:
        import mlflow  # noqa: F401
    except ImportError:
        return NOOP_WORKFLOW_OBSERVER

    os.environ.setdefault("MLFLOW_HTTP_REQUEST_TIMEOUT", "2")
    os.environ.setdefault("MLFLOW_HTTP_REQUEST_MAX_RETRIES", "0")
    return MlflowWorkflowObserver(
        tracking_uri=values["MLFLOW_TRACKING_URI"].strip(),
        experiment_name=values.get(
            "LLMOPS_EXPERIMENT_NAME",
            "pca-app-development-tracing",
        ).strip()
        or "pca-app-development-tracing",
        capture_content=tracing_configuration_allows_content(values),
    )


def workflow_observer_from_environment(
    environ: Mapping[str, str] | None = None,
) -> WorkflowObserver:
    """Build the existing content-gated workflow observer."""

    values = os.environ if environ is None else environ
    return _mlflow_observer_from_environment(values, allow_metrics_only=False)


def answer_workflow_observer_from_environment(
    environ: Mapping[str, str] | None = None,
) -> WorkflowObserver:
    """Build an answer observer that can emit scalar metrics without content."""

    values = os.environ if environ is None else environ
    return _mlflow_observer_from_environment(values, allow_metrics_only=True)
