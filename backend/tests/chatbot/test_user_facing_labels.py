from __future__ import annotations

from pathlib import Path
import unittest

from app.services.chatbot.chat import SYSTEM_PROMPT
from app.services.chatbot.impact_structured_chat import (
    IMPACT_ANSWER_PROMPT,
    _fact_label as impact_fact_label,
)
from app.services.chatbot.labels import (
    FORBIDDEN_TERMS,
    format_analysis_citation_label,
    format_fact_citation_label,
)
from app.services.chatbot.pca_structured_chat import (
    PCA_ANSWER_PROMPT,
    _fact_label as pca_fact_label,
)
from app.services.chatbot.overview_structured_chat import OVERVIEW_ANSWER_PROMPT
from app.services.chatbot.planner.facts import CapabilityFact
from app.services.chatbot.simulation_structured_chat import (
    SIMULATION_ANSWER_PROMPT,
    _fact_label as simulation_fact_label,
)
from app.services.chatbot.twodmap_structured_chat import (
    TWODMAP_ANSWER_PROMPT,
    _fact_label as twodmap_fact_label,
)


KNOWLEDGE_DIR = Path(__file__).resolve().parents[2] / "knowledge"


def _unknown_capability_fact(namespace: str) -> CapabilityFact:
    return CapabilityFact(
        fact_id=f"{namespace}:example",
        context_version="v1",
        capability_name="internal_capability_name",
        record_index=0,
        arguments={},
        values={},
        limitations=(),
    )


class UserFacingLabelsTest(unittest.TestCase):
    def test_knowledge_contains_no_forbidden_user_facing_terms(self) -> None:
        knowledge = "\n".join(
            path.read_text(encoding="utf-8") for path in sorted(KNOWLEDGE_DIR.glob("*.md"))
        ).casefold()
        knowledge_without_spaces = "".join(knowledge.split())

        for forbidden_term in FORBIDDEN_TERMS:
            with self.subTest(forbidden_term=forbidden_term):
                self.assertNotIn(
                    "".join(forbidden_term.casefold().split()),
                    knowledge_without_spaces,
                )

    def test_analysis_citation_label_uses_screen_name_and_region(self) -> None:
        self.assertEqual(
            format_analysis_citation_label("twodmap", "水戸市"),
            "4象限分析の結果 / 水戸市",
        )

    def test_unknown_analysis_screen_does_not_expose_internal_key(self) -> None:
        label = format_analysis_citation_label("future_internal_screen", "水戸市")

        self.assertEqual(label, "分析の結果 / 水戸市")
        self.assertNotIn("future_internal_screen", label)

    def test_fact_namespace_is_formatted_as_a_user_facing_screen_name(self) -> None:
        expected_labels = {
            "pca:example": "主成分分析の結果",
            "pca-method:example": "主成分分析の結果",
            "impact:example": "重回帰分析の結果",
            "twodmap:example": "4象限分析の結果",
            "simulation:example": "シミュレーションの結果",
            "overview:example": "現状把握の結果",
            "future:example": "分析結果",
        }

        for fact_id, expected_label in expected_labels.items():
            with self.subTest(fact_id=fact_id):
                self.assertEqual(format_fact_citation_label(fact_id), expected_label)

    def test_structured_fact_fallbacks_do_not_expose_capability_names(self) -> None:
        labels = (
            pca_fact_label(_unknown_capability_fact("pca")),
            impact_fact_label(_unknown_capability_fact("impact")),
            twodmap_fact_label(_unknown_capability_fact("twodmap")),
            simulation_fact_label(_unknown_capability_fact("simulation")),
        )

        self.assertEqual(
            labels,
            (
                "主成分分析の結果",
                "重回帰分析の結果",
                "4象限分析の結果",
                "シミュレーションの結果",
            ),
        )
        self.assertTrue(all("internal_capability_name" not in label for label in labels))

    def test_answer_prompts_use_only_user_facing_screen_names(self) -> None:
        prompts = (
            SYSTEM_PROMPT,
            PCA_ANSWER_PROMPT.system_prompt,
            IMPACT_ANSWER_PROMPT.system_prompt,
            TWODMAP_ANSWER_PROMPT.system_prompt,
            SIMULATION_ANSWER_PROMPT.system_prompt,
            OVERVIEW_ANSWER_PROMPT.system_prompt,
        )

        for prompt in prompts:
            for forbidden_term in FORBIDDEN_TERMS:
                with self.subTest(forbidden_term=forbidden_term, prompt=prompt[:40]):
                    self.assertNotIn(forbidden_term.casefold(), prompt.casefold())


if __name__ == "__main__":
    unittest.main()
