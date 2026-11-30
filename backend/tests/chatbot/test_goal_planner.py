from __future__ import annotations

import json
import unittest

from app.services.chatbot.planner.goal_planner import (
    EvidenceRole,
    GoalPlanningContext,
    GoalPlanningError,
    GoalStrategy,
    PlanningSubject,
    plan_question_goal,
)


class GoalPlannerTest(unittest.TestCase):
    def setUp(self) -> None:
        self.context = GoalPlanningContext(
            screen="simulation",
            region="水戸市",
            target="人口増減率",
            subjects=(
                PlanningSubject(
                    subject_id="feature:若年女性割合(%)",
                    label="若年女性割合(%)",
                    aliases=("若年女性割合",),
                ),
            ),
            evidence_roles=(
                EvidenceRole("changed_inputs", "変更した入力と個別予測変化量"),
                EvidenceRole("prediction_delta", "総予測変化量"),
            ),
        )

    def test_natural_phrase_resolves_to_allow_listed_subject_and_evidence(self) -> None:
        captured: dict[str, object] = {}

        def completion(**kwargs: object) -> str:
            captured.update(kwargs)
            return json.dumps({
                "strategy": "interpretive",
                "subject_ids": ["feature:若年女性割合(%)"],
                "evidence_roles": ["changed_inputs", "prediction_delta"],
            }, ensure_ascii=False)

        goal = plan_question_goal(
            api_key="secret",
            question="若年女性割合がこんなにきいているのはなぜ？",
            context=self.context,
            history=(
                {"role": "user", "content": "若年女性割合を10%増やした"},
                {"role": "assistant", "content": "試算結果を表示しました"},
            ),
            completion=completion,
        )

        self.assertEqual(goal.strategy, GoalStrategy.INTERPRETIVE)
        self.assertEqual(goal.subject_ids, ("feature:若年女性割合(%)",))
        self.assertNotIn("secret", str(captured["user_prompt"]))
        payload = json.loads(str(captured["user_prompt"]))
        self.assertEqual(payload["conversation"][-1]["content"], "試算結果を表示しました")

    def test_unknown_subject_from_model_is_rejected(self) -> None:
        def completion(**_kwargs: object) -> str:
            return json.dumps({
                "strategy": "interpretive",
                "subject_ids": ["feature:存在しない項目"],
                "evidence_roles": ["changed_inputs"],
            }, ensure_ascii=False)

        with self.assertRaisesRegex(GoalPlanningError, "unknown_subject"):
            plan_question_goal(
                api_key="secret",
                question="なぜ？",
                context=self.context,
                completion=completion,
            )

    def test_unknown_evidence_role_from_model_is_rejected(self) -> None:
        def completion(**_kwargs: object) -> str:
            return json.dumps({
                "strategy": "factual",
                "subject_ids": [],
                "evidence_roles": ["run_shell"],
            })

        with self.assertRaisesRegex(GoalPlanningError, "unknown_evidence_role"):
            plan_question_goal(
                api_key="secret",
                question="結果は？",
                context=self.context,
                completion=completion,
            )

    def test_invalid_json_is_rejected(self) -> None:
        with self.assertRaisesRegex(GoalPlanningError, "invalid_response"):
            plan_question_goal(
                api_key="secret",
                question="結果は？",
                context=self.context,
                completion=lambda **_kwargs: "not-json",
            )


if __name__ == "__main__":
    unittest.main()
