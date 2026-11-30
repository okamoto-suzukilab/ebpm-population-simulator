from __future__ import annotations

import unittest

from app.services.chatbot.answer.conversation import ConversationContext
from app.services.chatbot.answer.intent import resolve_chat_intent
from app.services.chatbot.answer.models import UiContext
from app.services.chatbot.planner.overview_question_intent import OVERVIEW_INTENT_RULES, OverviewAnswerIntent
from app.services.chatbot.planner.simulation_question_intent import SimulationAnswerIntent


class AnswerIntentTest(unittest.TestCase):
    def setUp(self) -> None:
        self.ui_context = UiContext(screen="simulation", region="水戸市", target="人口増減率")
        self.empty_conversation = ConversationContext(False, None)

    def test_chart_question_is_how_to_not_interpretive(self) -> None:
        decision = resolve_chat_intent(
            "要因分解の図の見方は？",
            ui_context=self.ui_context,
            conversation=self.empty_conversation,
            screen_intent=SimulationAnswerIntent("interpretive", (), ()),
        )
        self.assertEqual(decision.intent, "how_to")

    def test_next_candidate_terms_win_over_changed_input_terms(self) -> None:
        decision = resolve_chat_intent(
            "次に何を変えるべき？",
            ui_context=self.ui_context,
            conversation=self.empty_conversation,
            screen_intent=SimulationAnswerIntent("clarification", (), (), "unresolved_change_target"),
        )
        self.assertEqual(decision.intent, "next_candidates")

    def test_simulation_difference_question_uses_resolved_factual_intent(self) -> None:
        factual = SimulationAnswerIntent("factual", (), ("total_delta",))

        decision = resolve_chat_intent(
            "変更前と変更後の差は？",
            ui_context=self.ui_context,
            conversation=self.empty_conversation,
            screen_intent=factual,
        )

        self.assertEqual(decision.intent, "factual")
        self.assertIs(decision.screen_intent, factual)

    def test_two_region_comparison_keeps_comparison_answer_mode(self) -> None:
        decision = resolve_chat_intent(
            "水戸市と日立市を比較して",
            ui_context=self.ui_context,
            conversation=self.empty_conversation,
            screen_intent=SimulationAnswerIntent(
                "clarification", (), (), "region_mismatch"
            ),
        )

        self.assertEqual(decision.intent, "comparison")

    def test_general_knowledge_difference_precedes_comparison(self) -> None:
        decision = resolve_chat_intent(
            "相関と因果の違いは？",
            ui_context=self.ui_context,
            conversation=self.empty_conversation,
            screen_intent=SimulationAnswerIntent("unresolved", (), ()),
        )

        self.assertEqual(decision.intent, "general_knowledge")
        self.assertEqual(decision.knowledge_topic, "caution")

    def test_unknown_question_asks_once_then_uses_screen_guidance(self) -> None:
        unresolved = SimulationAnswerIntent("unresolved", (), ())
        first = resolve_chat_intent(
            "これってどうなの？",
            ui_context=self.ui_context,
            conversation=self.empty_conversation,
            screen_intent=unresolved,
        )
        second = resolve_chat_intent(
            "それについて知りたい",
            ui_context=self.ui_context,
            conversation=ConversationContext(True, None),
            screen_intent=unresolved,
        )
        self.assertEqual(first.intent, "clarification")
        self.assertEqual(second.intent, "how_to")


class OverviewAnswerIntentRulesTest(unittest.TestCase):
    def setUp(self) -> None:
        self.ui_context = UiContext(screen="overview", region="水戸市")
        self.empty_conversation = ConversationContext(False, None)

    def test_comparison_route_keeps_overview_clarification_instead_of_fixed_comparison(self) -> None:
        screen_intent = OverviewAnswerIntent("clarification", clarification_code="missing_compare_region")

        decision = resolve_chat_intent(
            "比較地域と何が違う？",
            ui_context=self.ui_context,
            conversation=self.empty_conversation,
            screen_intent=screen_intent,
            rules=OVERVIEW_INTENT_RULES,
        )

        self.assertEqual(decision.intent, "clarification")
        self.assertIs(decision.screen_intent, screen_intent)

    def test_deviation_score_definition_precedes_the_comparison_route(self) -> None:
        decision = resolve_chat_intent(
            "偏差値とは？",
            ui_context=self.ui_context,
            conversation=self.empty_conversation,
            screen_intent=OverviewAnswerIntent("interpretive"),
            rules=OVERVIEW_INTENT_RULES,
        )

        self.assertEqual(decision.intent, "general_knowledge")
        self.assertEqual(decision.knowledge_topic, "deviation_score")


if __name__ == "__main__":
    unittest.main()
