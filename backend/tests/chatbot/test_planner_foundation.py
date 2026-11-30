from __future__ import annotations

import unittest

from pydantic import ValidationError

from app.services.chatbot.planner import (
    CapabilityRegistry,
    CapabilitySpec,
    DEFAULT_CAPABILITY_REGISTRY,
    KnowledgeType,
    Operation,
    OperationAction,
    OperationPlan,
    PlannerScreen,
    validate_operation_plan,
)


class PlannerModelsTest(unittest.TestCase):
    def test_builds_immutable_bounded_plan(self) -> None:
        plan = OperationPlan(
            screen="pca",
            region="水戸市",
            operations=(
                Operation(action="select", object="pca_component", values=(1,)),
                Operation(action="rank", metric="mixing_ratio", limit=5),
                Operation(action="explain", aspects=("meaning", "caution")),
            ),
            knowledge_types=("analysis_result", "analysis_method"),
        )

        self.assertEqual(plan.screen, PlannerScreen.PCA)
        self.assertEqual(plan.operations[0].action, OperationAction.SELECT)
        self.assertEqual(plan.knowledge_types[0], KnowledgeType.ANALYSIS_RESULT)
        with self.assertRaises(ValidationError):
            plan.region = "日立市"  # type: ignore[misc]

    def test_rejects_extra_fields_and_unbounded_operations(self) -> None:
        with self.assertRaises(ValidationError):
            Operation(action="summarize", unexpected=True)  # type: ignore[call-arg]
        with self.assertRaises(ValidationError):
            OperationPlan(
                screen="pca",
                operations=tuple(Operation(action="summarize") for _ in range(11)),
            )


class CapabilityRegistryTest(unittest.TestCase):
    def test_default_registry_exposes_declared_pca_and_impact_capabilities(self) -> None:
        names = DEFAULT_CAPABILITY_REGISTRY.names()

        self.assertIn("get_pca_top_features", names)
        self.assertIn("get_impact_top_coefficients", names)
        self.assertTrue(all(item.screen == PlannerScreen.PCA for item in DEFAULT_CAPABILITY_REGISTRY.for_screen(PlannerScreen.PCA)))
        self.assertTrue(all(item.screen == PlannerScreen.IMPACT for item in DEFAULT_CAPABILITY_REGISTRY.for_screen(PlannerScreen.IMPACT)))

    def test_duplicate_capability_names_are_rejected(self) -> None:
        capability = CapabilitySpec(
            name="duplicate",
            screen=PlannerScreen.PCA,
            description="test",
            actions=frozenset({OperationAction.SELECT}),
            required_arguments=(),
            output_fields=(),
            limitations=(),
        )
        with self.assertRaisesRegex(ValueError, "duplicate capability"):
            CapabilityRegistry((capability, capability))


class PlanValidationTest(unittest.TestCase):
    def test_accepts_composed_pca_plan_and_lists_executable_capabilities(self) -> None:
        plan = OperationPlan(
            screen="pca",
            operations=(
                Operation(action="select", object="pca_component", values=(1,)),
                Operation(action="rank", metric="mixing_ratio", limit=5),
            ),
            knowledge_types=("analysis_result", "analysis_method"),
        )

        result = validate_operation_plan(plan)

        self.assertTrue(result.valid)
        self.assertEqual(result.capability_names, ("get_pca_top_features",))

    def test_lists_multiple_capabilities_required_by_composed_plan(self) -> None:
        plan = OperationPlan(
            screen="pca",
            operations=(
                Operation(action="select", object="pca_component", values=(1,)),
                Operation(action="rank", metric="mixing_ratio", limit=5),
                Operation(action="explain", aspects=("meaning",)),
            ),
        )

        result = validate_operation_plan(plan)

        self.assertTrue(result.valid)
        self.assertEqual(
            result.capability_names,
            ("get_pca_component_details", "get_pca_top_features"),
        )

    def test_explain_aspects_exclude_unrequested_region_score(self) -> None:
        plan = OperationPlan(
            screen="pca",
            region="水戸市",
            operations=(
                Operation(action="select", object="pca_component", values=(1,)),
                Operation(action="rank", metric="mixing_ratio", limit=5),
                Operation(action="explain", aspects=("meaning", "variance")),
            ),
        )

        result = validate_operation_plan(plan)

        self.assertTrue(result.valid)
        self.assertEqual(
            result.capability_names,
            ("get_pca_component_details", "get_pca_top_features"),
        )

    def test_rejects_unknown_explanation_aspect(self) -> None:
        plan = OperationPlan(
            screen="pca",
            operations=(
                Operation(action="select", object="pca_component", values=(1,)),
                Operation(action="explain", aspects=("made_up",)),
            ),
        )

        result = validate_operation_plan(plan)

        self.assertFalse(result.valid)
        self.assertIn("unsupported_aspect", [error.code for error in result.errors])

    def test_component_comparison_targets_component_details(self) -> None:
        plan = OperationPlan(
            screen="pca",
            operations=(
                Operation(action="select", object="pca_component", values=(1, 2)),
                Operation(action="compare", object="pca_component", values=(1, 2)),
            ),
        )

        result = validate_operation_plan(plan)

        self.assertTrue(result.valid)
        self.assertEqual(result.capability_names, ("get_pca_component_details",))

    def test_multi_component_rank_is_rejected_before_execution(self) -> None:
        plan = OperationPlan(
            screen="pca",
            operations=(
                Operation(action="select", object="pca_component", values=(1, 2)),
                Operation(action="rank", metric="mixing_ratio", limit=5),
            ),
        )

        result = validate_operation_plan(plan)

        self.assertFalse(result.valid)
        self.assertIn("multi_component_rank_unsupported", [error.code for error in result.errors])

    def test_next_step_has_a_dedicated_execution_target(self) -> None:
        result = validate_operation_plan(
            OperationPlan(
                screen="pca",
                operations=(Operation(action="recommend_next"),),
            )
        )

        self.assertTrue(result.valid)
        self.assertEqual(result.capability_names, ("get_pca_next_step_guidance",))

    def test_variable_overlap_has_general_interpretation_target(self) -> None:
        result = validate_operation_plan(
            OperationPlan(
                screen="pca",
                operations=(
                    Operation(
                        action="explain",
                        object="pca_variables",
                        aspects=("variable_overlap",),
                    ),
                ),
            )
        )

        self.assertTrue(result.valid)
        self.assertEqual(result.capability_names, ("get_pca_interpretation_guidance",))

    def test_general_and_labeling_guidance_have_interpretation_target(self) -> None:
        for aspect in ("general_interpretation", "labeling_guidance"):
            with self.subTest(aspect=aspect):
                result = validate_operation_plan(
                    OperationPlan(
                        screen="pca",
                        operations=(
                            Operation(action="explain", object="pca_method", aspects=(aspect,)),
                        ),
                    )
                )
                self.assertTrue(result.valid)
                self.assertEqual(
                    result.capability_names,
                    ("get_pca_interpretation_guidance",),
                )

    def test_rejects_capability_when_required_argument_is_missing(self) -> None:
        plan = OperationPlan(
            screen="pca",
            operations=(Operation(action="rank", metric="mixing_ratio", limit=5),),
        )

        result = validate_operation_plan(plan)

        self.assertFalse(result.valid)
        self.assertEqual(result.capability_names, ())
        self.assertEqual([error.code for error in result.errors], ["missing_required_arguments"])
        self.assertIn("get_pca_top_features requires: component", result.errors[0].detail)

    def test_execution_targets_match_object_metric_and_required_arguments(self) -> None:
        registry = CapabilityRegistry(
            (
                CapabilitySpec(
                    name="executable",
                    screen=PlannerScreen.PCA,
                    description="matching capability",
                    actions=frozenset({OperationAction.SELECT, OperationAction.RANK}),
                    required_arguments=("component", "limit"),
                    output_fields=(),
                    limitations=(),
                    accepted_objects=frozenset({"pca_component"}),
                    accepted_metrics=frozenset({"mixing_ratio"}),
                ),
                CapabilitySpec(
                    name="wrong_object",
                    screen=PlannerScreen.PCA,
                    description="object does not match",
                    actions=frozenset({OperationAction.SELECT, OperationAction.RANK}),
                    required_arguments=("component", "limit"),
                    output_fields=(),
                    limitations=(),
                    accepted_objects=frozenset({"region"}),
                    accepted_metrics=frozenset({"mixing_ratio"}),
                ),
                CapabilitySpec(
                    name="wrong_metric",
                    screen=PlannerScreen.PCA,
                    description="metric does not match",
                    actions=frozenset({OperationAction.SELECT, OperationAction.RANK}),
                    required_arguments=("component", "limit"),
                    output_fields=(),
                    limitations=(),
                    accepted_objects=frozenset({"pca_component"}),
                    accepted_metrics=frozenset({"deviation_score"}),
                ),
                CapabilitySpec(
                    name="missing_argument",
                    screen=PlannerScreen.PCA,
                    description="required argument is missing",
                    actions=frozenset({OperationAction.SELECT, OperationAction.RANK}),
                    required_arguments=("component", "region", "limit"),
                    output_fields=(),
                    limitations=(),
                    accepted_objects=frozenset({"pca_component"}),
                    accepted_metrics=frozenset({"mixing_ratio"}),
                ),
            )
        )
        plan = OperationPlan(
            screen="pca",
            operations=(
                Operation(action="select", object="pca_component", values=(1,)),
                Operation(action="rank", metric="mixing_ratio", limit=5),
            ),
        )

        result = validate_operation_plan(plan, registry)

        self.assertTrue(result.valid)
        self.assertEqual(result.capability_names, ("executable",))

    def test_resolves_multiple_capabilities_for_independent_selected_objects(self) -> None:
        plan = OperationPlan(
            screen="pca",
            operations=(
                Operation(action="select", object="pca_screen", values=("current",)),
                Operation(action="select", object="pca_component", values=(1,)),
            ),
        )

        result = validate_operation_plan(plan)

        self.assertTrue(result.valid)
        self.assertEqual(
            result.capability_names,
            ("get_pca_screen_summary", "get_pca_component_details"),
        )

    def test_resolves_independent_select_and_rank_without_dropping_targets(self) -> None:
        result = validate_operation_plan(
            OperationPlan(
                screen="pca",
                operations=(
                    Operation(action="select", object="pca_screen", values=("current",)),
                    Operation(action="select", object="pca_component", values=(1,)),
                    Operation(action="rank", metric="mixing_ratio", limit=5),
                ),
            )
        )

        self.assertTrue(result.valid)
        self.assertEqual(
            result.capability_names,
            ("get_pca_screen_summary", "get_pca_top_features"),
        )
        self.assertEqual(
            [dict(item.arguments) for item in result.invocations],
            [{}, {"component": 1, "limit": 5}],
        )

    def test_rejects_composed_plan_when_one_target_lacks_required_arguments(self) -> None:
        result = validate_operation_plan(
            OperationPlan(
                screen="pca",
                operations=(
                    Operation(action="select", object="pca_component", values=(1,)),
                    Operation(action="rank", metric="mixing_ratio", limit=5),
                    Operation(action="explain", object="region", aspects=("score",)),
                ),
            )
        )

        self.assertFalse(result.valid)
        self.assertEqual(result.capability_names, ())
        self.assertIn("missing_required_arguments", {error.code for error in result.errors})

    def test_binds_aspects_separately_for_independent_capabilities(self) -> None:
        result = validate_operation_plan(
            OperationPlan(
                screen="pca",
                operations=(
                    Operation(
                        action="explain",
                        object="pca_method",
                        aspects=("general_interpretation",),
                    ),
                    Operation(
                        action="explain",
                        object="pca_variables",
                        aspects=("variable_overlap",),
                    ),
                ),
            )
        )

        self.assertTrue(result.valid)
        self.assertEqual(result.capability_names, ("get_pca_interpretation_guidance",))
        self.assertEqual(
            dict(result.invocations[0].arguments),
            {"aspects": ("general_interpretation", "variable_overlap")},
        )

    def test_collects_shape_errors_without_executing_plan(self) -> None:
        plan = OperationPlan(
            screen="pca",
            operations=(
                Operation(action="select", object="pca_component", values=(0,)),
                Operation(action="rank"),
                Operation(action="compare", values=(1,)),
                Operation(action="intersect"),
            ),
        )

        result = validate_operation_plan(plan)
        codes = {error.code for error in result.errors}

        self.assertFalse(result.valid)
        self.assertIn("invalid_component", codes)
        self.assertIn("rank_requires_metric_and_limit", codes)
        self.assertIn("compare_requires_two_values", codes)
        self.assertIn("intersect_requires_key", codes)

    def test_rejects_operations_without_registered_capability(self) -> None:
        plan = OperationPlan(
            screen="overview",
            operations=(Operation(action="rank", metric="x", limit=3),),
        )

        result = validate_operation_plan(plan)

        self.assertEqual([error.code for error in result.errors], ["unsupported_operation"])

    def test_rejects_unknown_objects_and_metrics(self) -> None:
        plan = OperationPlan(
            screen="pca",
            operations=(
                Operation(action="select", object="unknown_object", values=(1,)),
                Operation(action="rank", metric="unknown_metric", limit=5),
            ),
        )

        result = validate_operation_plan(plan)
        codes = {error.code for error in result.errors}

        self.assertIn("unsupported_object", codes)
        self.assertIn("unsupported_metric", codes)

    def test_clarification_is_an_explicit_registered_capability(self) -> None:
        plan = OperationPlan(
            screen="pca",
            operations=(Operation(action="clarify"),),
        )

        result = validate_operation_plan(plan)

        self.assertTrue(result.valid)
        self.assertIn("request_pca_clarification", result.capability_names)

    def test_rejects_duplicate_knowledge_types(self) -> None:
        plan = OperationPlan(
            screen="pca",
            operations=(Operation(action="summarize"),),
            knowledge_types=("analysis_result", "analysis_result"),
        )

        result = validate_operation_plan(plan)

        self.assertIn("duplicate_knowledge_type", [error.code for error in result.errors])


if __name__ == "__main__":
    unittest.main()
