from __future__ import annotations

import unittest

from app.services.chatbot.answer.models import AnswerTrace, ChatAnswer


class ChatAnswerModelTest(unittest.TestCase):
    def test_trace_is_not_exposed_in_http_response(self) -> None:
        trace = AnswerTrace(
            intent="factual",
            capability_names=("get_simulation_prediction_delta",),
            fact_ids=("fact-1",),
            fallback_reason=None,
            rejected_claim_count=0,
            latency_ms=12,
            model=None,
            prompt_tokens=None,
            completion_tokens=None,
            answer_mode="simulation_structured",
        )
        answer = ChatAnswer(
            answer="回答",
            answer_mode="simulation_structured",
            sources=(),
            citations=(),
            caveats=(),
            suggested_questions=(),
            context_version="ctx-1",
            omitted_claim_count=0,
            trace=trace,
        )

        response = answer.to_response()

        self.assertNotIn("trace", response)
        self.assertEqual(response["answer"], "回答")
        self.assertEqual(response["omitted_claim_count"], 0)


if __name__ == "__main__":
    unittest.main()
