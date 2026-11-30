"""Owner-only governance boundaries for the local MLflow development server."""

from __future__ import annotations

import hmac
import logging
import os
from dataclasses import dataclass
from datetime import datetime, timedelta
from typing import Any, Mapping
from urllib.parse import urlparse
from zoneinfo import ZoneInfo


LOGGER = logging.getLogger(__name__)
TOKYO = ZoneInfo("Asia/Tokyo")
JUDGE_COST_METRIC = "llm_judge.estimated_cost_usd"
JUDGE_ENABLED_TAG = "llm_judge.enabled"


class GovernanceError(RuntimeError):
    """Base error exposed to the thin HTTP/CLI boundaries."""


class GovernanceConfigurationError(GovernanceError):
    """Raised when a safe local governance configuration is unavailable."""


class RetentionConfirmationError(GovernanceError):
    """Raised when a destructive request does not confirm a safe cutoff."""


class JudgeBudgetUnavailableError(GovernanceError):
    """Raised when paid judge execution cannot be proven to fit the budget."""


@dataclass(frozen=True, slots=True)
class GovernanceSettings:
    tracking_uri: str
    experiment_name: str
    owner_token: str
    retention_days: int = 30
    max_traces_per_delete: int = 100
    monthly_judge_budget_usd: float = 10.0

    def __post_init__(self) -> None:
        if not is_local_tracking_uri(self.tracking_uri):
            raise GovernanceConfigurationError(
                "管理操作のMLflow tracking URIは開発PC内に限定してください。"
            )
        if not self.experiment_name.strip():
            raise GovernanceConfigurationError("MLflow experiment名が必要です。")
        if len(self.owner_token) < 16:
            raise GovernanceConfigurationError(
                "LLMOPS_OWNER_TOKENには16文字以上の専用tokenが必要です。"
            )
        if self.retention_days < 30:
            raise GovernanceConfigurationError(
                "LLMOPS_RETENTION_DAYSは30日未満にできません。"
            )
        if self.max_traces_per_delete <= 0 or self.monthly_judge_budget_usd <= 0:
            raise GovernanceConfigurationError("管理上限には正の値が必要です。")

    @classmethod
    def from_environment(
        cls, environment: Mapping[str, str] | None = None
    ) -> "GovernanceSettings":
        values = os.environ if environment is None else environment
        tracking_uri = values.get("MLFLOW_TRACKING_URI", "").strip()
        owner_token = values.get("LLMOPS_OWNER_TOKEN", "").strip()
        if not tracking_uri:
            raise GovernanceConfigurationError("MLFLOW_TRACKING_URIが設定されていません。")
        if not is_local_tracking_uri(tracking_uri):
            raise GovernanceConfigurationError(
                "管理操作のMLflow tracking URIは開発PC内に限定してください。"
            )
        if len(owner_token) < 16:
            raise GovernanceConfigurationError(
                "LLMOPS_OWNER_TOKENには16文字以上の専用tokenが必要です。"
            )
        retention_days = _positive_int(values, "LLMOPS_RETENTION_DAYS", 30)
        if retention_days < 30:
            raise GovernanceConfigurationError(
                "LLMOPS_RETENTION_DAYSは30日未満にできません。"
            )
        max_traces = _positive_int(values, "LLMOPS_MAX_TRACES_PER_DELETE", 100)
        budget = _positive_float(values, "LLMOPS_EVAL_MONTHLY_BUDGET_USD", 10.0)
        return cls(
            tracking_uri=tracking_uri,
            experiment_name=(
                values.get("LLMOPS_EXPERIMENT_NAME")
                or values.get("MLFLOW_EXPERIMENT_NAME")
                or "pca-app-development-tracing"
            ).strip(),
            owner_token=owner_token,
            retention_days=retention_days,
            max_traces_per_delete=max_traces,
            monthly_judge_budget_usd=budget,
        )


@dataclass(frozen=True, slots=True)
class RetentionResult:
    cutoff_timestamp: int
    matched_count: int
    oldest_timestamp: int | None
    newest_timestamp: int | None
    deleted_count: int
    dry_run: bool

    def to_dict(self) -> dict[str, int | bool | None]:
        return {
            "cutoff_timestamp": self.cutoff_timestamp,
            "matched_count": self.matched_count,
            "oldest_timestamp": self.oldest_timestamp,
            "newest_timestamp": self.newest_timestamp,
            "deleted_count": self.deleted_count,
            "dry_run": self.dry_run,
        }


@dataclass(frozen=True, slots=True)
class JudgeBudgetStatus:
    month: str
    budget_usd: float
    spent_usd: float
    projected_cost_usd: float
    allowed: bool

    def to_dict(self) -> dict[str, str | float | bool]:
        return {
            "month": self.month,
            "budget_usd": self.budget_usd,
            "spent_usd": self.spent_usd,
            "projected_cost_usd": self.projected_cost_usd,
            "allowed": self.allowed,
        }


def _positive_int(values: Mapping[str, str], name: str, default: int) -> int:
    try:
        value = int(values.get(name, str(default)))
    except ValueError as exc:
        raise GovernanceConfigurationError(f"{name}には整数を指定してください。") from exc
    if value <= 0:
        raise GovernanceConfigurationError(f"{name}には正の値を指定してください。")
    return value


def _positive_float(values: Mapping[str, str], name: str, default: float) -> float:
    try:
        value = float(values.get(name, str(default)))
    except ValueError as exc:
        raise GovernanceConfigurationError(f"{name}には数値を指定してください。") from exc
    if value <= 0:
        raise GovernanceConfigurationError(f"{name}には正の値を指定してください。")
    return value


def is_loopback_host(host: str | None) -> bool:
    if not host:
        return False
    normalized = host.strip().lower().strip("[]")
    return normalized in {"127.0.0.1", "::1", "localhost", "::ffff:127.0.0.1"}


def is_local_tracking_uri(uri: str) -> bool:
    parsed = urlparse(uri)
    if parsed.username or parsed.password:
        return False
    if parsed.scheme == "sqlite":
        return not parsed.netloc
    if parsed.scheme == "file":
        return not parsed.netloc or is_loopback_host(parsed.hostname)
    return parsed.scheme in {"http", "https"} and is_loopback_host(parsed.hostname)


def owner_token_matches(expected: str, supplied: str | None) -> bool:
    if not supplied:
        return False
    return hmac.compare_digest(expected.encode("utf-8"), supplied.encode("utf-8"))


def create_mlflow_client(tracking_uri: str) -> Any:
    try:
        from mlflow import MlflowClient
    except ImportError as exc:  # pragma: no cover - base runtime intentionally omits MLflow
        raise GovernanceConfigurationError(
            "MLflow管理機能にはrequirements-eval.txtの依存が必要です。"
        ) from exc
    return MlflowClient(tracking_uri=tracking_uri)


def _experiment_id(client: Any, experiment_name: str) -> str:
    try:
        experiment = client.get_experiment_by_name(experiment_name)
    except Exception as exc:
        raise GovernanceConfigurationError(
            "設定済みMLflow experimentを確認できません。"
        ) from exc
    if experiment is None:
        raise GovernanceConfigurationError(
            f"設定済みexperiment「{experiment_name}」が見つかりません。"
        )
    return str(experiment.experiment_id)


def retention_cutoff_millis(now: datetime, retention_days: int) -> int:
    aware_now = now if now.tzinfo is not None else now.replace(tzinfo=TOKYO)
    # ``delete_traces`` includes the maximum timestamp. Subtract one millisecond so
    # a trace that is exactly 30 days old is retained until it exceeds the period.
    return int((aware_now - timedelta(days=retention_days)).timestamp() * 1000) - 1


def inspect_or_delete_expired_traces(
    *,
    settings: GovernanceSettings,
    dry_run: bool,
    confirmed_cutoff_timestamp: int | None = None,
    now: datetime | None = None,
    client: Any | None = None,
) -> RetentionResult:
    """Inspect or delete one bounded batch older than the confirmed cutoff."""

    current_time = now or datetime.now(TOKYO)
    safe_cutoff = retention_cutoff_millis(current_time, settings.retention_days)
    if dry_run:
        cutoff = safe_cutoff
    else:
        if confirmed_cutoff_timestamp is None:
            raise RetentionConfirmationError(
                "dry-runで得たcutoff_timestampの明示確認が必要です。"
            )
        if confirmed_cutoff_timestamp > safe_cutoff:
            raise RetentionConfirmationError(
                "30日以内のtraceを含むcutoff_timestampは指定できません。"
            )
        cutoff = confirmed_cutoff_timestamp

    active_client = client or create_mlflow_client(settings.tracking_uri)
    experiment_id = _experiment_id(active_client, settings.experiment_name)
    try:
        traces = active_client.search_traces(
            locations=[experiment_id],
            filter_string=f"timestamp_ms <= {cutoff}",
            max_results=settings.max_traces_per_delete,
            order_by=["timestamp_ms ASC"],
            include_spans=False,
        )
    except Exception as exc:
        raise GovernanceError("期限切れtraceを確認できません。") from exc
    timestamps = [int(trace.info.request_time) for trace in traces]
    deleted_count = 0
    if not dry_run and timestamps:
        try:
            deleted_count = int(
                active_client.delete_traces(
                    experiment_id=experiment_id,
                    max_timestamp_millis=cutoff,
                    max_traces=settings.max_traces_per_delete,
                )
            )
        except Exception as exc:
            raise GovernanceError("期限切れtraceを削除できませんでした。") from exc
        LOGGER.info(
            "MLflow retention deletion completed: count=%s cutoff_timestamp=%s executed_at=%s",
            deleted_count,
            cutoff,
            current_time.isoformat(),
        )
    return RetentionResult(
        cutoff_timestamp=cutoff,
        matched_count=len(timestamps),
        oldest_timestamp=min(timestamps) if timestamps else None,
        newest_timestamp=max(timestamps) if timestamps else None,
        deleted_count=deleted_count,
        dry_run=dry_run,
    )


def judge_budget_status(
    *,
    settings: GovernanceSettings,
    projected_cost_usd: float = 0.0,
    now: datetime | None = None,
    client: Any | None = None,
) -> JudgeBudgetStatus:
    """Fail closed unless this month's paid judge spend can be read and bounded."""

    if projected_cost_usd < 0:
        raise ValueError("projected_cost_usd must not be negative")
    current_time = (now or datetime.now(TOKYO)).astimezone(TOKYO)
    month_start = current_time.replace(day=1, hour=0, minute=0, second=0, microsecond=0)
    active_client = client or create_mlflow_client(settings.tracking_uri)
    experiment_id = _experiment_id(active_client, settings.experiment_name)
    try:
        filter_string = (
            f"attributes.start_time >= {int(month_start.timestamp() * 1000)} "
            f"and tags.`{JUDGE_ENABLED_TAG}` = 'true'"
        )
        runs: list[Any] = []
        page_token: str | None = None
        while True:
            page = active_client.search_runs(
                experiment_ids=[experiment_id],
                filter_string=filter_string,
                max_results=1000,
                page_token=page_token,
            )
            runs.extend(page)
            page_token = getattr(page, "token", None)
            if not page_token:
                break
        costs: list[float] = []
        for run in runs:
            value = run.data.metrics.get(JUDGE_COST_METRIC)
            if value is None:
                raise ValueError("judge run is missing its cost metric")
            costs.append(float(value))
        spent = sum(costs)
    except Exception as exc:
        raise JudgeBudgetUnavailableError(
            "当月のLLM judge費用を確認できないため、有料judgeを停止しました。"
        ) from exc
    budget = settings.monthly_judge_budget_usd
    return JudgeBudgetStatus(
        month=month_start.strftime("%Y-%m"),
        budget_usd=budget,
        spent_usd=round(spent, 8),
        projected_cost_usd=projected_cost_usd,
        allowed=(spent + projected_cost_usd) <= budget,
    )


def require_judge_budget(
    *,
    settings: GovernanceSettings,
    projected_cost_usd: float,
    now: datetime | None = None,
    client: Any | None = None,
) -> JudgeBudgetStatus:
    status = judge_budget_status(
        settings=settings,
        projected_cost_usd=projected_cost_usd,
        now=now,
        client=client,
    )
    if not status.allowed:
        raise JudgeBudgetUnavailableError(
            "月次10 USDの上限を超えるため、有料LLM judgeを停止しました。"
        )
    return status


def promote_prompt_alias(
    *,
    settings: GovernanceSettings,
    prompt_name: str,
    alias: str,
    version: int,
    client: Any | None = None,
) -> dict[str, str | int]:
    """Move an alias only after an explicit owner request; evaluation never calls this."""

    if not prompt_name.strip() or not alias.strip() or version <= 0:
        raise ValueError("prompt_name、alias、正のversionが必要です。")
    active_client = client or create_mlflow_client(settings.tracking_uri)
    try:
        prompt_version = active_client.get_prompt_version(prompt_name, version)
        if prompt_version is None:
            raise GovernanceError("指定されたprompt versionが見つかりません。")
        active_client.set_prompt_alias(name=prompt_name, alias=alias, version=version)
    except GovernanceError:
        raise
    except Exception as exc:
        raise GovernanceError("prompt aliasを更新できませんでした。") from exc
    LOGGER.info(
        "MLflow prompt alias promoted: prompt=%s alias=%s version=%s",
        prompt_name,
        alias,
        version,
    )
    return {"prompt_name": prompt_name, "alias": alias, "version": version}
