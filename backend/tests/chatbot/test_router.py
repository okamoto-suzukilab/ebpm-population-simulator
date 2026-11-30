from __future__ import annotations

import unittest
from dataclasses import FrozenInstanceError

from app.services.chatbot.router import IntentRoute, route_intent


class IntentRouterTest(unittest.TestCase):
    def test_routes_manual_question(self) -> None:
        route = route_intent("Excelファイルをアップロードする手順を教えて")
        self.assertEqual(route.intent, "manual/how_to")
        self.assertEqual(route.required_evidence, ("documentation:manual",))
        self.assertFalse(route.needs_clarification)

    def test_explicit_operation_question_wins_over_pca_feature_name(self) -> None:
        route = route_intent("PCA画面の操作方法を教えて", "pca")

        self.assertEqual(route.intent, "manual/how_to")
        self.assertEqual(route.required_evidence, ("documentation:manual",))

    def test_tab_role_question_is_answered_from_the_manual(self) -> None:
        route = route_intent("このタブの役割を教えて", "pca")

        self.assertEqual(route.intent, "manual/how_to")
        self.assertEqual(route.required_evidence, ("documentation:manual",))
        self.assertFalse(route.needs_clarification)

    def test_tab_capability_question_wins_over_feature_name(self) -> None:
        route = route_intent("シミュレーションタブでは何ができますか", "simulation")

        self.assertEqual(route.intent, "manual/how_to")

    def test_failure_language_takes_priority_over_feature(self) -> None:
        route = route_intent("シミュレーション画面が動かない", "simulation")
        self.assertEqual(route.intent, "troubleshooting")
        self.assertEqual(
            route.required_evidence,
            ("documentation:troubleshooting", "analysis:simulation"),
        )

    def test_interpretation_uses_current_screen_evidence(self) -> None:
        route = route_intent("水戸市の主成分の意味を教えて", "pca")
        self.assertEqual(route.intent, "analysis_interpretation")
        self.assertEqual(route.required_evidence, ("analysis:pca",))
        self.assertFalse(route.needs_clarification)

    def test_interpretation_without_region_needs_clarification(self) -> None:
        route = route_intent("この結果はどういう意味ですか", "pca")
        self.assertTrue(route.needs_clarification)

    def test_impact_question_requires_target(self) -> None:
        route = route_intent("水戸市への影響を解釈して", "impact")
        self.assertTrue(route.needs_clarification)

    def test_impact_question_with_region_and_target_is_complete(self) -> None:
        route = route_intent("水戸市の人口への影響を解釈して", "impact")
        self.assertFalse(route.needs_clarification)

    def test_comparison_requires_two_named_regions(self) -> None:
        incomplete = route_intent("水戸市と比較して", "overview")
        complete = route_intent("水戸市と日立市の人口を比較して", "overview")
        self.assertTrue(incomplete.needs_clarification)
        self.assertFalse(complete.needs_clarification)

    def test_all_region_comparison_does_not_require_names(self) -> None:
        route = route_intent("全地域の人口を比較して", "overview")
        self.assertEqual(route.intent, "comparison")
        self.assertFalse(route.needs_clarification)

    def test_simulation_requires_region_and_target(self) -> None:
        incomplete = route_intent("将来をシミュレーションして")
        complete = route_intent("水戸市の人口を増やしたらどうなるかシミュレーションして")
        self.assertTrue(incomplete.needs_clarification)
        self.assertFalse(complete.needs_clarification)
        self.assertEqual(complete.required_evidence, ("analysis:simulation",))

    def test_out_of_scope_is_explicit(self) -> None:
        route = route_intent("明日の天気を教えて", "overview")
        self.assertEqual(route.intent, "out_of_scope")
        self.assertEqual(route.required_evidence, ())
        self.assertFalse(route.needs_clarification)

    def test_empty_and_unrecognised_messages_are_unknown(self) -> None:
        self.assertEqual(route_intent(" ").intent, "unknown")
        self.assertTrue(route_intent("こんにちは").needs_clarification)

    def test_japanese_screen_alias_is_supported(self) -> None:
        route = route_intent("水戸市の結果の読み方は？", "主成分")
        self.assertEqual(route.required_evidence, ("analysis:pca",))

    def test_result_is_immutable(self) -> None:
        route = route_intent("使い方を教えて")
        with self.assertRaises(FrozenInstanceError):
            route.intent = "unknown"  # type: ignore[misc]
        self.assertIsInstance(route, IntentRoute)


if __name__ == "__main__":
    unittest.main()
