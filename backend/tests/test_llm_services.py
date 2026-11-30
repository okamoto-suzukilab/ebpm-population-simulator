from __future__ import annotations

import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

from openai import OpenAIError

from app.services.analysis import (
    impact_explanation,
    overview_explanation,
    pca_labeling,
    summary_explanation,
    twodmap_explanation,
)
from app.services.llm.client import chat_completion, chat_completion_with_usage
from app.services.llm.errors import LLMErrorKind, map_openai_error
from app.services.llm.prompt_registry import PromptContract, get_prompt


class SharedClientTests(unittest.TestCase):
    @patch("app.services.llm.client.OpenAI")
    def test_chat_completion_with_usage_returns_only_provider_reported_tokens(self, openai_cls: Mock):
        openai_cls.return_value.chat.completions.create.return_value = SimpleNamespace(
            model="gpt-reported",
            choices=[SimpleNamespace(message=SimpleNamespace(content=" result "))],
            usage=SimpleNamespace(prompt_tokens=12, completion_tokens=4),
        )
        prompt = PromptContract(name="test-usage", system_prompt="system", max_tokens=100)

        result = chat_completion_with_usage(
            api_key="session-key", model="gpt-test", prompt=prompt, user_prompt="data"
        )

        self.assertEqual(result.text, "result")
        self.assertEqual(result.model, "gpt-reported")
        self.assertEqual(result.prompt_tokens, 12)
        self.assertEqual(result.completion_tokens, 4)

    @patch("app.services.llm.client.OpenAI")
    def test_chat_completion_uses_contract_without_retaining_api_key(self, openai_cls: Mock):
        create = openai_cls.return_value.chat.completions.create
        create.return_value = SimpleNamespace(
            choices=[SimpleNamespace(message=SimpleNamespace(content="  result  "))]
        )
        prompt = PromptContract(
            name="test",
            system_prompt="system",
            max_tokens=123,
            temperature=0.2,
            response_format={"type": "json_object"},
        )

        result = chat_completion(
            api_key="session-key",
            model="gpt-test",
            prompt=prompt,
            user_prompt="data",
        )

        self.assertEqual(result, "result")
        openai_cls.assert_called_once_with(api_key="session-key")
        kwargs = create.call_args.kwargs
        self.assertEqual(kwargs["model"], "gpt-test")
        self.assertEqual(kwargs["max_tokens"], 123)
        self.assertEqual(kwargs["response_format"], {"type": "json_object"})
        self.assertNotIn("api_key", kwargs)

    def test_error_mapping_does_not_expose_provider_message(self):
        error = map_openai_error(OpenAIError("api_key=secret-value"))

        self.assertEqual(error.kind, LLMErrorKind.PROVIDER)
        self.assertNotIn("secret-value", str(error))


class PromptContractTests(unittest.TestCase):
    def test_required_screen_prompts_are_registered(self):
        expected = {
            "analysis.overview.v1": overview_explanation.PROMPT,
            "analysis.impact.variable.v1": impact_explanation.VARIABLE_PROMPT,
            "analysis.impact.contribution.v1": impact_explanation.CONTRIBUTION_PROMPT,
            "analysis.impact.gap.v1": impact_explanation.GAP_PROMPT,
            "analysis.twodmap.quadrant.v1": twodmap_explanation.SECTION_PROMPT,
            "analysis.twodmap.causality.v1": twodmap_explanation.CAUSAL_PROMPT,
            "analysis.twodmap.policy.v1": twodmap_explanation.POLICY_PROMPT,
            "analysis.summary.v1": summary_explanation.PROMPT,
            "analysis.pca.labels.v1": pca_labeling.PROMPT,
        }

        for name, contract in expected.items():
            self.assertIs(get_prompt(name), contract)

    def test_existing_required_headings_are_part_of_contracts(self):
        self.assertIn("### 偏回帰係数の妥当性", impact_explanation.VARIABLE_PROMPT.required_headings)
        self.assertIn("## 現実の方が大きい項目", impact_explanation.GAP_PROMPT.required_headings)
        self.assertIn("### 自然増減率", summary_explanation.PROMPT.required_headings)


class MigratedExplanationTests(unittest.TestCase):
    @patch("app.services.analysis.overview_explanation.chat_completion", return_value="overview")
    def test_overview_preserves_string_output(self, completion: Mock):
        result = overview_explanation.generate_overview_explanation(
            "key",
            {"selected_region": "A市", "metrics": [{"metric": "人口増減率", "selected_value": 0.01}]},
            model="gpt-test",
        )

        self.assertEqual(result, "overview")
        self.assertIs(completion.call_args.kwargs["prompt"], overview_explanation.PROMPT)

    @patch("app.services.analysis.impact_explanation.chat_completion", return_value="impact")
    def test_contribution_preserves_response_shape(self, completion: Mock):
        result = impact_explanation.generate_contribution_explanation(
            "key",
            {"targets": {"転入率": {"contributions": {"labels": ["雇用"], "values": [0.2]}}}},
        )

        self.assertEqual(result, {"explanation_a": "impact", "explanation_b": ""})
        self.assertIs(completion.call_args.kwargs["prompt"], impact_explanation.CONTRIBUTION_PROMPT)

    @patch("app.services.analysis.twodmap_explanation.chat_completion", return_value="本文")
    def test_twodmap_preserves_fixed_output_headings(self, completion: Mock):
        result = twodmap_explanation.generate_twodmap_explanation(
            "key",
            {
                "region": "A市",
                "points": [
                    {"name": "雇用", "x": 1.0, "y": 0.2, "quadrant": "強み×機会"},
                ],
            },
        )

        self.assertEqual(completion.call_count, 6)
        for heading in twodmap_explanation.OUTPUT_HEADINGS:
            self.assertIn(heading, result)

    @patch("app.services.analysis.summary_explanation.chat_completion", return_value="summary")
    def test_summary_preserves_string_output(self, completion: Mock):
        result = summary_explanation.generate_summary("key", "overview", "map", "A市")

        self.assertEqual(result, "summary")
        self.assertIs(completion.call_args.kwargs["prompt"], summary_explanation.PROMPT)

    @patch(
        "app.services.analysis.pca_labeling.chat_completion",
        return_value='{"PC1": "都市機能"}',
    )
    def test_pca_labeling_uses_json_contract(self, completion: Mock):
        result = pca_labeling.generate_pc_labels("key", [[0.5]], ["人口"])

        self.assertEqual(result, {"PC1": "都市機能"})
        self.assertEqual(completion.call_args.kwargs["prompt"].response_format, {"type": "json_object"})


if __name__ == "__main__":
    unittest.main()
