from __future__ import annotations

import unittest

from app.services.chatbot.answer.display import format_display_number, resolve_display_digits


class AnswerDisplayTest(unittest.TestCase):
    def test_formats_each_numeric_role_without_changing_the_source_value(self) -> None:
        value = 1.23456789

        self.assertEqual(format_display_number(value, role="prediction_delta", with_sign=True), "+1.235")
        self.assertEqual(value, 1.23456789)
        self.assertEqual(format_display_number(0.125, role="requested_change"), "0.13")

    def test_nonzero_value_rounded_to_zero_is_not_described_as_zero(self) -> None:
        self.assertEqual(format_display_number(0.0004, role="prediction_delta"), "0.001未満")
        self.assertEqual(format_display_number(-0.0004, role="prediction_delta", with_sign=True), "-0.001未満")
        self.assertEqual(format_display_number(0.04, role="requested_change_deviation"), "0.1未満")

    def test_collision_between_roles_adds_only_the_needed_digits(self) -> None:
        digits = resolve_display_digits({"requested_change": 0.2, "value_after": 0.2004})

        self.assertEqual(digits, {"requested_change": 2, "value_after": 2})

    def test_collision_between_values_in_the_same_role_increases_precision(self) -> None:
        digits = resolve_display_digits({"prediction_delta": (0.00041, 0.00049)})

        self.assertEqual(digits, {"prediction_delta": 1})


class OverviewDisplayRoleTest(unittest.TestCase):
    def test_overview_roles_match_the_screen_precision(self) -> None:
        self.assertEqual(format_display_number(-0.4444, role="rate_percent"), "-0.44")
        self.assertEqual(format_display_number(50.3189, role="deviation_score"), "50.3")
        self.assertEqual(format_display_number(2.0, role="rank"), "2")


if __name__ == "__main__":
    unittest.main()
