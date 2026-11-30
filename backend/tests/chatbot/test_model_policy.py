from __future__ import annotations

import unittest
from unittest.mock import patch

from app.services.llm.model_policy import (
    DEFAULT_MODEL,
    ModelPolicy,
    fallback_after_rate_limit,
    estimated_cost_within_limit,
    resolve_policy,
    rollout_allows_policy,
)


class ModelPolicyTest(unittest.TestCase):
    def test_disabled_feature_preserves_legacy_default(self) -> None:
        result = resolve_policy("balanced", env={})
        self.assertFalse(result.enabled)
        self.assertEqual(result.policy, ModelPolicy.FAST)
        self.assertEqual(result.model, DEFAULT_MODEL)

    def test_disabled_feature_preserves_explicit_legacy_model(self) -> None:
        result = resolve_policy("deployment-model", env={})
        self.assertEqual(result.model, "deployment-model")

    def test_policy_models_are_deployment_configuration(self) -> None:
        result = resolve_policy(
            "balanced",
            env={
                "PCA_LLM_MODEL_POLICY_ENABLED": "true",
                "PCA_LLM_MODEL_BALANCED": "approved-balanced-model",
            },
        )
        self.assertEqual(result.model, "approved-balanced-model")
        self.assertEqual(result.fallback_policy, ModelPolicy.FAST)

    def test_deep_requires_separate_opt_in(self) -> None:
        result = resolve_policy("deep", env={"PCA_LLM_MODEL_POLICY_ENABLED": "true"})
        self.assertEqual(result.policy, ModelPolicy.BALANCED)

    def test_deep_can_be_enabled_explicitly(self) -> None:
        result = resolve_policy(
            "deep",
            env={"PCA_LLM_MODEL_POLICY_ENABLED": "true", "PCA_LLM_DEEP_ENABLED": "true"},
        )
        self.assertEqual(result.policy, ModelPolicy.DEEP)

    def test_unknown_policy_is_rejected_when_feature_is_enabled(self) -> None:
        with self.assertRaises(ValueError):
            resolve_policy("unknown", env={"PCA_LLM_MODEL_POLICY_ENABLED": "true"})

    def test_rollout_is_deterministic_and_honours_boundaries(self) -> None:
        self.assertFalse(rollout_allows_policy("anonymous-session", {"PCA_LLM_POLICY_ROLLOUT_PERCENT": "0"}))
        self.assertTrue(rollout_allows_policy("anonymous-session", {"PCA_LLM_POLICY_ROLLOUT_PERCENT": "100"}))
        first = rollout_allows_policy("anonymous-session", {"PCA_LLM_POLICY_ROLLOUT_PERCENT": "50"})
        self.assertEqual(first, rollout_allows_policy("anonymous-session", {"PCA_LLM_POLICY_ROLLOUT_PERCENT": "50"}))

    def test_rollout_can_keep_subject_on_legacy_default(self) -> None:
        result = resolve_policy(
            "balanced",
            env={"PCA_LLM_MODEL_POLICY_ENABLED": "true", "PCA_LLM_POLICY_ROLLOUT_PERCENT": "0"},
            rollout_subject="anonymous-session",
        )
        self.assertFalse(result.enabled)
        self.assertEqual(result.model, DEFAULT_MODEL)

    def test_optional_cost_limit_requires_a_known_estimate(self) -> None:
        env = {"PCA_LLM_MAX_ESTIMATED_COST_USD": "0.01"}
        self.assertTrue(estimated_cost_within_limit(0.005, env))
        self.assertFalse(estimated_cost_within_limit(0.02, env))
        self.assertFalse(estimated_cost_within_limit(None, env))

    @patch.dict("os.environ", {"PCA_LLM_MODEL_FAST": "fallback-model"}, clear=True)
    def test_rate_limit_falls_back_once_to_fast(self) -> None:
        balanced = resolve_policy("balanced", env={"PCA_LLM_MODEL_POLICY_ENABLED": "true"})
        fallback = fallback_after_rate_limit(balanced)
        self.assertIsNotNone(fallback)
        assert fallback is not None
        self.assertEqual(fallback.policy, ModelPolicy.FAST)
        self.assertEqual(fallback.model, "fallback-model")
        self.assertIsNone(fallback_after_rate_limit(fallback))


if __name__ == "__main__":
    unittest.main()
