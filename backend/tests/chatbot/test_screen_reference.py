from __future__ import annotations

import unittest

from app.services.chatbot.screen_reference import (
    describe_open_screen,
    expand_query_with_screen,
    mentions_current_screen,
    screen_label,
)


class ScreenReferenceTest(unittest.TestCase):
    def test_deictic_question_is_expanded_with_the_open_screen(self) -> None:
        self.assertEqual(
            expand_query_with_screen("このタブの役割を教えて", "pca"),
            "主成分分析タブ このタブの役割を教えて",
        )

    def test_question_without_a_deictic_reference_is_left_alone(self) -> None:
        self.assertEqual(
            expand_query_with_screen("各タブの役割を教えて", "pca"),
            "各タブの役割を教えて",
        )

    def test_unknown_screen_leaves_the_question_alone(self) -> None:
        self.assertEqual(
            expand_query_with_screen("このタブの役割を教えて", "unknown-screen"),
            "このタブの役割を教えて",
        )
        self.assertEqual(expand_query_with_screen("この画面は？", None), "この画面は？")

    def test_screen_names_stay_user_facing(self) -> None:
        self.assertEqual(screen_label("twodmap"), "4象限分析")
        self.assertEqual(screen_label("twodmap", numbered=True), "(5)4象限分析")
        self.assertIsNone(screen_label(None))

    def test_prompt_line_names_the_open_screen_and_is_empty_when_unknown(self) -> None:
        self.assertIn("(6)シミュレーション", describe_open_screen("simulation"))
        self.assertEqual(describe_open_screen("その他"), "")

    def test_screen_reference_detection_covers_common_japanese_wording(self) -> None:
        self.assertTrue(mentions_current_screen("今の画面で何ができますか"))
        self.assertFalse(mentions_current_screen("重回帰分析タブで何ができますか"))


if __name__ == "__main__":
    unittest.main()
