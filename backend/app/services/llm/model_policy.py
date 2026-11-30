"""Cost-safe model policy resolution.

Model identifiers are deployment configuration, not a product guarantee.  This
module never creates an API client and never stores a user's API key.
"""

from __future__ import annotations

import os
import hashlib
from dataclasses import dataclass
from enum import Enum
from typing import Mapping


class ModelPolicy(str, Enum):
    FAST = "fast"
    BALANCED = "balanced"
    DEEP = "deep"


@dataclass(frozen=True)
class PolicySelection:
    policy: ModelPolicy
    model: str
    fallback_policy: ModelPolicy | None
    max_output_tokens: int
    enabled: bool


DEFAULT_MODEL = "gpt-4o-mini"
_DEFAULT_MODELS = {
    ModelPolicy.FAST: DEFAULT_MODEL,
    ModelPolicy.BALANCED: "gpt-4.1-mini",
    ModelPolicy.DEEP: "gpt-4.1",
}
_OUTPUT_LIMITS = {
    ModelPolicy.FAST: 700,
    ModelPolicy.BALANCED: 1100,
    ModelPolicy.DEEP: 1600,
}


def _is_enabled(value: str | None) -> bool:
    return (value or "").strip().lower() in {"1", "true", "yes", "on"}


def policy_feature_enabled(env: Mapping[str, str] | None = None) -> bool:
    values = os.environ if env is None else env
    return _is_enabled(values.get("PCA_LLM_MODEL_POLICY_ENABLED"))


def rollout_allows_policy(subject_id: str, env: Mapping[str, str] | None = None) -> bool:
    """Deterministically admit an anonymous subject to the configured rollout."""
    values = os.environ if env is None else env
    try:
        percentage = int(values.get("PCA_LLM_POLICY_ROLLOUT_PERCENT", "100"))
    except ValueError as exc:
        raise ValueError("PCA_LLM_POLICY_ROLLOUT_PERCENT must be an integer") from exc
    if not 0 <= percentage <= 100:
        raise ValueError("PCA_LLM_POLICY_ROLLOUT_PERCENT must be between 0 and 100")
    bucket = int.from_bytes(hashlib.sha256(subject_id.encode("utf-8")).digest()[:4], "big") % 100
    return bucket < percentage


def estimated_cost_within_limit(
    estimated_cost_usd: float | None, env: Mapping[str, str] | None = None
) -> bool:
    """Apply an optional per-answer estimate gate without embedding model prices."""
    values = os.environ if env is None else env
    raw_limit = values.get("PCA_LLM_MAX_ESTIMATED_COST_USD", "").strip()
    if not raw_limit:
        return True
    try:
        limit = float(raw_limit)
    except ValueError as exc:
        raise ValueError("PCA_LLM_MAX_ESTIMATED_COST_USD must be numeric") from exc
    if limit < 0:
        raise ValueError("PCA_LLM_MAX_ESTIMATED_COST_USD must not be negative")
    return estimated_cost_usd is not None and estimated_cost_usd <= limit


def resolve_policy(
    requested: str | ModelPolicy | None,
    *,
    env: Mapping[str, str] | None = None,
    rollout_subject: str | None = None,
) -> PolicySelection:
    """Resolve a role to a configured model without making a network call.

    The feature flag is off by default.  While off, legacy model identifiers
    remain valid and the historical low-cost default is preserved.  ``deep``
    additionally requires a separate opt-in to prevent accidental high-cost use.
    """
    values = os.environ if env is None else env
    feature_enabled = policy_feature_enabled(values)
    if feature_enabled and rollout_subject is not None:
        feature_enabled = rollout_allows_policy(rollout_subject, values)
    raw = requested.value if isinstance(requested, ModelPolicy) else (requested or "").strip()

    if not feature_enabled:
        legacy_model = raw if raw and raw not in {item.value for item in ModelPolicy} else DEFAULT_MODEL
        return PolicySelection(ModelPolicy.FAST, legacy_model, None, _OUTPUT_LIMITS[ModelPolicy.FAST], False)

    try:
        policy = ModelPolicy(raw or ModelPolicy.FAST.value)
    except ValueError as exc:
        raise ValueError("model_policy must be one of: fast, balanced, deep") from exc

    if policy is ModelPolicy.DEEP and not _is_enabled(values.get("PCA_LLM_DEEP_ENABLED")):
        policy = ModelPolicy.BALANCED

    model = values.get(f"PCA_LLM_MODEL_{policy.value.upper()}", _DEFAULT_MODELS[policy]).strip()
    if not model:
        raise ValueError(f"configured model for {policy.value} must not be empty")
    fallback = None if policy is ModelPolicy.FAST else ModelPolicy.FAST
    return PolicySelection(policy, model, fallback, _OUTPUT_LIMITS[policy], True)


def fallback_after_rate_limit(selection: PolicySelection) -> PolicySelection | None:
    """Return the single permitted fallback; callers must not retry repeatedly."""
    if selection.fallback_policy is None:
        return None
    return resolve_policy(
        selection.fallback_policy,
        env={
            "PCA_LLM_MODEL_POLICY_ENABLED": "true",
            "PCA_LLM_MODEL_FAST": os.environ.get("PCA_LLM_MODEL_FAST", DEFAULT_MODEL),
        },
    )
