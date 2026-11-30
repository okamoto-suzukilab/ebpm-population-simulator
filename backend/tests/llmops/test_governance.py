from __future__ import annotations

import unittest
from datetime import datetime
from types import SimpleNamespace
from unittest.mock import Mock, patch

from fastapi.testclient import TestClient

from app.main import app
from app.services.llmops.governance import (
    GovernanceConfigurationError,
    GovernanceSettings,
    GovernanceError,
    JudgeBudgetUnavailableError,
    RetentionConfirmationError,
    inspect_or_delete_expired_traces,
    is_local_tracking_uri,
    judge_budget_status,
    promote_prompt_alias,
    require_judge_budget,
    retention_cutoff_millis,
)


OWNER_TOKEN = "owner-token-for-tests-only"
NOW = datetime.fromisoformat("2026-08-16T12:00:00+09:00")


def _settings(**overrides) -> GovernanceSettings:
    values = {
        "tracking_uri": "http://127.0.0.1:5000",
        "experiment_name": "pca-app-development-tracing",
        "owner_token": OWNER_TOKEN,
        "retention_days": 30,
        "max_traces_per_delete": 2,
        "monthly_judge_budget_usd": 10.0,
    }
    values.update(overrides)
    return GovernanceSettings(**values)


def _trace(timestamp: int):
    return SimpleNamespace(info=SimpleNamespace(request_time=timestamp))


def _run(cost: float):
    return SimpleNamespace(data=SimpleNamespace(metrics={"llm_judge.estimated_cost_usd": cost}))


class GovernanceConfigurationTest(unittest.TestCase):
    def test_allows_only_local_tracking_stores(self) -> None:
        for uri in (
            "http://127.0.0.1:5000",
            "http://localhost:5000",
            "http://[::1]:5000",
            "sqlite:////tmp/mlflow.db",
            "file:///tmp/mlruns",
        ):
            with self.subTest(uri=uri):
                self.assertTrue(is_local_tracking_uri(uri))
        self.assertFalse(is_local_tracking_uri("https://mlflow.example.com"))
        self.assertFalse(is_local_tracking_uri("file://fileserver/mlruns"))
        self.assertFalse(is_local_tracking_uri("http://owner:secret@127.0.0.1:5000"))

    def test_rejects_remote_uri_short_token_and_retention_below_30_days(self) -> None:
        base = {
            "MLFLOW_TRACKING_URI": "http://127.0.0.1:5000",
            "LLMOPS_OWNER_TOKEN": OWNER_TOKEN,
        }
        for override in (
            {"MLFLOW_TRACKING_URI": "https://mlflow.example.com"},
            {"LLMOPS_OWNER_TOKEN": "short"},
            {"LLMOPS_RETENTION_DAYS": "29"},
        ):
            with self.subTest(override=override), self.assertRaises(
                GovernanceConfigurationError
            ):
                GovernanceSettings.from_environment({**base, **override})


class RetentionServiceTest(unittest.TestCase):
    def test_exactly_30_day_old_trace_is_outside_the_deletion_cutoff(self) -> None:
        exact_boundary = int(
            datetime.fromisoformat("2026-07-17T12:00:00+09:00").timestamp() * 1000
        )
        self.assertEqual(retention_cutoff_millis(NOW, 30), exact_boundary - 1)

    def test_dry_run_reports_bounded_expired_batch_without_deleting(self) -> None:
        client = Mock()
        client.get_experiment_by_name.return_value = SimpleNamespace(experiment_id="42")
        client.search_traces.return_value = [_trace(1000), _trace(2000)]

        result = inspect_or_delete_expired_traces(
            settings=_settings(), dry_run=True, now=NOW, client=client
        )

        self.assertTrue(result.dry_run)
        self.assertEqual(result.matched_count, 2)
        self.assertEqual(result.oldest_timestamp, 1000)
        self.assertEqual(result.newest_timestamp, 2000)
        self.assertEqual(result.deleted_count, 0)
        client.delete_traces.assert_not_called()
        search = client.search_traces.call_args.kwargs
        self.assertEqual(search["locations"], ["42"])
        self.assertEqual(search["max_results"], 2)
        self.assertIn(str(result.cutoff_timestamp), search["filter_string"])

    def test_delete_requires_confirmed_cutoff_and_uses_same_bounded_condition(self) -> None:
        client = Mock()
        client.get_experiment_by_name.return_value = SimpleNamespace(experiment_id="42")
        client.search_traces.return_value = [_trace(1000), _trace(2000)]
        client.delete_traces.return_value = 2
        dry_run = inspect_or_delete_expired_traces(
            settings=_settings(), dry_run=True, now=NOW, client=client
        )
        client.reset_mock()
        client.get_experiment_by_name.return_value = SimpleNamespace(experiment_id="42")
        client.search_traces.return_value = [_trace(1000), _trace(2000)]
        client.delete_traces.return_value = 2

        result = inspect_or_delete_expired_traces(
            settings=_settings(),
            dry_run=False,
            confirmed_cutoff_timestamp=dry_run.cutoff_timestamp,
            now=NOW,
            client=client,
        )

        self.assertEqual(result.cutoff_timestamp, dry_run.cutoff_timestamp)
        self.assertEqual(result.deleted_count, 2)
        client.delete_traces.assert_called_once_with(
            experiment_id="42",
            max_timestamp_millis=dry_run.cutoff_timestamp,
            max_traces=2,
        )

    def test_delete_rejects_missing_confirmation_and_any_cutoff_within_30_days(self) -> None:
        client = Mock()
        with self.assertRaises(RetentionConfirmationError):
            inspect_or_delete_expired_traces(
                settings=_settings(), dry_run=False, now=NOW, client=client
            )
        dry_run = inspect_or_delete_expired_traces(
            settings=_settings(),
            dry_run=True,
            now=NOW,
            client=Mock(
                get_experiment_by_name=Mock(return_value=SimpleNamespace(experiment_id="42")),
                search_traces=Mock(return_value=[]),
            ),
        )
        with self.assertRaises(RetentionConfirmationError):
            inspect_or_delete_expired_traces(
                settings=_settings(),
                dry_run=False,
                confirmed_cutoff_timestamp=dry_run.cutoff_timestamp + 1,
                now=NOW,
                client=client,
            )
        client.delete_traces.assert_not_called()

    def test_mlflow_search_failure_is_an_explicit_governance_error(self) -> None:
        client = Mock()
        client.get_experiment_by_name.return_value = SimpleNamespace(experiment_id="42")
        client.search_traces.side_effect = RuntimeError("offline")
        with self.assertRaisesRegex(GovernanceError, "確認できません"):
            inspect_or_delete_expired_traces(
                settings=_settings(), dry_run=True, now=NOW, client=client
            )


class JudgeBudgetTest(unittest.TestCase):
    def test_uses_tokyo_month_and_stops_only_paid_judge_at_cap(self) -> None:
        client = Mock()
        client.get_experiment_by_name.return_value = SimpleNamespace(experiment_id="42")
        client.search_runs.return_value = [_run(4.0), _run(5.5)]

        status = judge_budget_status(
            settings=_settings(),
            projected_cost_usd=0.5,
            now=NOW,
            client=client,
        )

        self.assertEqual(status.month, "2026-08")
        self.assertEqual(status.spent_usd, 9.5)
        self.assertTrue(status.allowed)
        with self.assertRaises(JudgeBudgetUnavailableError):
            require_judge_budget(
                settings=_settings(),
                projected_cost_usd=0.51,
                now=NOW,
                client=client,
            )
        # Code-based scorers do not call the paid-judge gate and remain available.
        client.search_runs.assert_called()

    def test_fails_closed_when_monthly_spend_cannot_be_read(self) -> None:
        client = Mock()
        client.get_experiment_by_name.return_value = SimpleNamespace(experiment_id="42")
        client.search_runs.side_effect = RuntimeError("offline")
        with self.assertRaises(JudgeBudgetUnavailableError):
            require_judge_budget(
                settings=_settings(),
                projected_cost_usd=0.1,
                now=NOW,
                client=client,
            )

    def test_fails_closed_when_a_paid_judge_run_has_no_cost_metric(self) -> None:
        client = Mock()
        client.get_experiment_by_name.return_value = SimpleNamespace(experiment_id="42")
        client.search_runs.return_value = [
            SimpleNamespace(data=SimpleNamespace(metrics={}))
        ]
        with self.assertRaises(JudgeBudgetUnavailableError):
            require_judge_budget(
                settings=_settings(),
                projected_cost_usd=0.1,
                now=NOW,
                client=client,
            )


class PromptPromotionTest(unittest.TestCase):
    def test_moves_alias_only_to_an_existing_immutable_version(self) -> None:
        client = Mock()
        client.get_prompt_version.return_value = SimpleNamespace(version=3)

        result = promote_prompt_alias(
            settings=_settings(),
            prompt_name="chatbot.answer",
            alias="production",
            version=3,
            client=client,
        )

        self.assertEqual(result["version"], 3)
        client.set_prompt_alias.assert_called_once_with(
            name="chatbot.answer", alias="production", version=3
        )


class GovernanceRouteTest(unittest.TestCase):
    def setUp(self) -> None:
        self.environment = {
            "MLFLOW_TRACKING_URI": "http://127.0.0.1:5000",
            "LLMOPS_EXPERIMENT_NAME": "pca-app-development-tracing",
            "LLMOPS_OWNER_TOKEN": OWNER_TOKEN,
            "LLMOPS_RETENTION_DAYS": "30",
        }

    def test_rejects_non_loopback_and_wrong_owner_token_before_service(self) -> None:
        service = Mock()
        with (
            patch.dict("os.environ", self.environment, clear=False),
            patch(
                "app.api.routes.llmops_admin.inspect_or_delete_expired_traces", service
            ),
        ):
            remote = TestClient(app)
            self.assertEqual(
                remote.delete("/api/admin/llmops/traces/expired").status_code, 403
            )
            local = TestClient(app, client=("127.0.0.1", 50000))
            response = local.delete(
                "/api/admin/llmops/traces/expired",
                headers={"X-LLMOps-Owner-Token": "wrong-owner-token-value"},
            )
        self.assertEqual(response.status_code, 401)
        service.assert_not_called()

    def test_all_admin_operations_reject_a_wrong_owner_token(self) -> None:
        with patch.dict("os.environ", self.environment, clear=False):
            local = TestClient(app, client=("127.0.0.1", 50000))
            responses = (
                local.delete(
                    "/api/admin/llmops/traces/expired",
                    headers={"X-LLMOps-Owner-Token": "wrong-owner-token-value"},
                ),
                local.get(
                    "/api/admin/llmops/evaluation/budget",
                    headers={"X-LLMOps-Owner-Token": "wrong-owner-token-value"},
                ),
                local.post(
                    "/api/admin/llmops/prompts/aliases",
                    headers={"X-LLMOps-Owner-Token": "wrong-owner-token-value"},
                    json={"prompt_name": "chatbot.answer", "alias": "production", "version": 1},
                ),
            )
        self.assertEqual([response.status_code for response in responses], [401, 401, 401])

    def test_owner_can_dry_run_but_unconfirmed_delete_is_rejected(self) -> None:
        dry_result = SimpleNamespace(
            to_dict=Mock(
                return_value={
                    "cutoff_timestamp": 123,
                    "matched_count": 2,
                    "oldest_timestamp": 1,
                    "newest_timestamp": 2,
                    "deleted_count": 0,
                    "dry_run": True,
                }
            )
        )
        with (
            patch.dict("os.environ", self.environment, clear=False),
            patch(
                "app.api.routes.llmops_admin.inspect_or_delete_expired_traces",
                return_value=dry_result,
            ) as service,
        ):
            local = TestClient(app, client=("127.0.0.1", 50000))
            response = local.delete(
                "/api/admin/llmops/traces/expired?dry_run=true",
                headers={"X-LLMOps-Owner-Token": OWNER_TOKEN},
            )
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json()["matched_count"], 2)
        self.assertTrue(service.call_args.kwargs["dry_run"])

        with patch.dict("os.environ", self.environment, clear=False):
            local = TestClient(app, client=("127.0.0.1", 50000))
            response = local.delete(
                "/api/admin/llmops/traces/expired?dry_run=false",
                headers={"X-LLMOps-Owner-Token": OWNER_TOKEN},
            )
        self.assertEqual(response.status_code, 409)


if __name__ == "__main__":
    unittest.main()
