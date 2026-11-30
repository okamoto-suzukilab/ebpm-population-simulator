from __future__ import annotations

import unittest

from app.services.chatbot.planner import (
    CapabilityRegistry,
    CapabilitySpec,
    Operation,
    OperationAction,
    OperationPlan,
    PlanExecutionError,
    PlannerScreen,
    execute_operation_plan,
)


def _registry() -> CapabilityRegistry:
    return CapabilityRegistry(
        (
            CapabilitySpec(
                name="screen_summary",
                screen=PlannerScreen.PCA,
                description="screen summary",
                actions=frozenset({OperationAction.SELECT}),
                required_arguments=(),
                output_fields=("summary",),
                limitations=("summary limit",),
                accepted_objects=frozenset({"pca_screen"}),
            ),
            CapabilitySpec(
                name="component_details",
                screen=PlannerScreen.PCA,
                description="component details",
                actions=frozenset({OperationAction.SELECT}),
                required_arguments=("component",),
                output_fields=("component", "label"),
                limitations=("component limit",),
                accepted_objects=frozenset({"pca_component"}),
            ),
        )
    )


def _plan() -> OperationPlan:
    return OperationPlan(
        screen="pca",
        operations=(
            Operation(action="select", object="pca_screen", values=("current",)),
            Operation(action="select", object="pca_component", values=(1,)),
        ),
    )


class OperationPlanExecutorTest(unittest.TestCase):
    def test_executes_selected_capabilities_in_registry_order(self) -> None:
        calls: list[tuple[str, dict[str, object]]] = []

        def screen_summary(arguments):
            calls.append(("screen_summary", dict(arguments)))
            return {"summary": "PCA summary"}

        def component_details(arguments):
            calls.append(("component_details", dict(arguments)))
            return {"component": arguments["component"], "label": "PC1"}

        result = execute_operation_plan(
            _plan(),
            {
                "component_details": component_details,
                "screen_summary": screen_summary,
                "unregistered": lambda _arguments: self.fail("must not execute"),
            },
            _registry(),
        )

        self.assertEqual(
            [item.capability_name for item in result.capabilities],
            ["screen_summary", "component_details"],
        )
        self.assertEqual(calls, [("screen_summary", {}), ("component_details", {"component": 1})])
        self.assertEqual(dict(result.capabilities[1].records[0]), {"component": 1, "label": "PC1"})
        self.assertEqual(result.capabilities[1].limitations, ("component limit",))

    def test_executes_independent_select_and_rank_capabilities(self) -> None:
        registry = CapabilityRegistry(
            (
                CapabilitySpec(
                    name="screen_summary",
                    screen=PlannerScreen.PCA,
                    description="screen summary",
                    actions=frozenset({OperationAction.SELECT}),
                    required_arguments=(),
                    output_fields=("summary",),
                    limitations=(),
                    accepted_objects=frozenset({"pca_screen"}),
                ),
                CapabilitySpec(
                    name="top_features",
                    screen=PlannerScreen.PCA,
                    description="top features",
                    actions=frozenset({OperationAction.SELECT, OperationAction.RANK}),
                    required_arguments=("component", "limit"),
                    output_fields=("component", "limit"),
                    limitations=(),
                    accepted_objects=frozenset({"pca_component"}),
                    accepted_metrics=frozenset({"mixing_ratio"}),
                ),
            )
        )
        plan = OperationPlan(
            screen="pca",
            operations=(
                Operation(action="select", object="pca_screen", values=("current",)),
                Operation(action="select", object="pca_component", values=(1,)),
                Operation(action="rank", metric="mixing_ratio", limit=5),
            ),
        )

        result = execute_operation_plan(
            plan,
            {
                "screen_summary": lambda arguments: {"summary": str(dict(arguments))},
                "top_features": lambda arguments: {
                    "component": arguments["component"],
                    "limit": arguments["limit"],
                },
            },
            registry,
        )

        self.assertEqual(
            [item.capability_name for item in result.capabilities],
            ["screen_summary", "top_features"],
        )
        self.assertEqual(dict(result.capabilities[0].arguments), {})
        self.assertEqual(
            dict(result.capabilities[1].arguments),
            {"component": 1, "limit": 5},
        )

    def test_executes_multiple_aspects_without_global_binding_conflict(self) -> None:
        registry = CapabilityRegistry(
            (
                CapabilitySpec(
                    name="guidance",
                    screen=PlannerScreen.PCA,
                    description="guidance",
                    actions=frozenset({OperationAction.EXPLAIN}),
                    required_arguments=("aspects",),
                    output_fields=("aspects",),
                    limitations=(),
                    accepted_objects=frozenset({"pca_method", "pca_variables"}),
                    accepted_aspects=frozenset({"general", "overlap"}),
                ),
            )
        )
        plan = OperationPlan(
            screen="pca",
            operations=(
                Operation(action="explain", object="pca_method", aspects=("general",)),
                Operation(action="explain", object="pca_variables", aspects=("overlap",)),
            ),
        )

        result = execute_operation_plan(
            plan,
            {"guidance": lambda arguments: {"aspects": arguments["aspects"]}},
            registry,
        )

        self.assertEqual(
            dict(result.capabilities[0].arguments),
            {"aspects": ("general", "overlap")},
        )

    def test_binds_different_aspects_to_each_capability(self) -> None:
        registry = CapabilityRegistry(
            (
                CapabilitySpec(
                    name="method_guidance",
                    screen=PlannerScreen.PCA,
                    description="method guidance",
                    actions=frozenset({OperationAction.EXPLAIN}),
                    required_arguments=("aspects",),
                    output_fields=("aspects",),
                    limitations=(),
                    accepted_objects=frozenset({"pca_method"}),
                    accepted_aspects=frozenset({"general"}),
                ),
                CapabilitySpec(
                    name="variable_guidance",
                    screen=PlannerScreen.PCA,
                    description="variable guidance",
                    actions=frozenset({OperationAction.EXPLAIN}),
                    required_arguments=("aspects",),
                    output_fields=("aspects",),
                    limitations=(),
                    accepted_objects=frozenset({"pca_variables"}),
                    accepted_aspects=frozenset({"overlap"}),
                ),
            )
        )
        plan = OperationPlan(
            screen="pca",
            operations=(
                Operation(action="explain", object="pca_method", aspects=("general",)),
                Operation(action="explain", object="pca_variables", aspects=("overlap",)),
            ),
        )

        result = execute_operation_plan(
            plan,
            {
                "method_guidance": lambda arguments: {"aspects": arguments["aspects"]},
                "variable_guidance": lambda arguments: {"aspects": arguments["aspects"]},
            },
            registry,
        )

        self.assertEqual(
            [dict(item.arguments) for item in result.capabilities],
            [{"aspects": ("general",)}, {"aspects": ("overlap",)}],
        )

    def test_invalid_plan_does_not_execute_handlers(self) -> None:
        calls: list[str] = []
        plan = OperationPlan(
            screen="pca",
            operations=(Operation(action="rank", metric="mixing_ratio", limit=5),),
        )

        with self.assertRaises(PlanExecutionError) as raised:
            execute_operation_plan(
                plan,
                {"get_pca_top_features": lambda _arguments: calls.append("called")},
            )

        self.assertEqual(raised.exception.code, "invalid_plan")
        self.assertIn(
            "missing_required_arguments",
            {error.code for error in raised.exception.validation_errors},
        )
        self.assertEqual(calls, [])

    def test_missing_handler_is_rejected_before_any_handler_runs(self) -> None:
        calls: list[str] = []

        with self.assertRaises(PlanExecutionError) as raised:
            execute_operation_plan(
                _plan(),
                {"screen_summary": lambda _arguments: calls.append("called")},
                _registry(),
            )

        self.assertEqual(raised.exception.code, "missing_handler")
        self.assertEqual(raised.exception.capability_name, "component_details")
        self.assertEqual(calls, [])

    def test_rejects_output_fields_not_declared_by_capability(self) -> None:
        handlers = {
            "screen_summary": lambda _arguments: {"summary": "ok", "raw_data": "must not leak"},
            "component_details": lambda arguments: {
                "component": arguments["component"],
                "label": "PC1",
            },
        }

        with self.assertRaises(PlanExecutionError) as raised:
            execute_operation_plan(_plan(), handlers, _registry())

        self.assertEqual(raised.exception.code, "invalid_output_fields")
        self.assertEqual(raised.exception.capability_name, "screen_summary")

    def test_accepts_multiple_records_with_declared_output_fields(self) -> None:
        registry = CapabilityRegistry(
            (
                CapabilitySpec(
                    name="top_features",
                    screen=PlannerScreen.PCA,
                    description="top features",
                    actions=frozenset({OperationAction.SELECT}),
                    required_arguments=("component",),
                    output_fields=("feature", "mixing_ratio", "rank"),
                    limitations=(),
                    accepted_objects=frozenset({"pca_component"}),
                ),
            )
        )
        plan = OperationPlan(
            screen="pca",
            operations=(
                Operation(action="select", object="pca_component", values=(1,)),
            ),
        )

        result = execute_operation_plan(
            plan,
            {
                "top_features": lambda _arguments: (
                    {"feature": "人口", "mixing_ratio": 0.6, "rank": 1},
                    {"feature": "住宅", "mixing_ratio": 0.4, "rank": 2},
                )
            },
            registry,
        )

        self.assertEqual(len(result.capabilities[0].records), 2)

    def test_wraps_handler_failure_with_capability_name(self) -> None:
        def fail(_arguments):
            raise RuntimeError("internal details")

        with self.assertRaises(PlanExecutionError) as raised:
            execute_operation_plan(
                OperationPlan(
                    screen="pca",
                    operations=(
                        Operation(action="select", object="pca_screen", values=("current",)),
                    ),
                ),
                {"screen_summary": fail},
                _registry(),
            )

        self.assertEqual(raised.exception.code, "capability_failed")
        self.assertEqual(raised.exception.capability_name, "screen_summary")


if __name__ == "__main__":
    unittest.main()
