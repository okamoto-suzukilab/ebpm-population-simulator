from __future__ import annotations

import copy
import unittest

import numpy as np

from app.services.chatbot.retriever import search


class RetrieverTests(unittest.TestCase):
    def test_cosine_ranking_normalizes_vectors(self) -> None:
        chunks = [
            {"text": "diagonal", "source": "a", "embedding": [10.0, 10.0]},
            {"text": "same direction", "source": "b", "embedding": [0.5, 0.0]},
        ]
        hits = search(chunks, [2.0, 0.0], top_k=2)
        self.assertEqual([hit["text"] for hit in hits], ["same direction", "diagonal"])
        self.assertAlmostEqual(hits[0]["similarity"], 1.0)

    def test_top_k_and_minimum_similarity(self) -> None:
        chunks = [
            {"text": "good", "source": "a", "embedding": [1.0, 0.0]},
            {"text": "weak", "source": "b", "embedding": [0.5, 1.0]},
            {"text": "bad", "source": "c", "embedding": [-1.0, 0.0]},
        ]
        self.assertEqual(len(search(chunks, [1.0, 0.0], top_k=1)), 1)
        self.assertEqual(
            [hit["text"] for hit in search(chunks, [1.0, 0.0], minimum_similarity=0.9)],
            ["good"],
        )
        self.assertEqual(search(chunks, [-0.5, -1.0], minimum_similarity=0.99), [])

    def test_suppresses_duplicate_chunks_but_allows_two_parts_per_section(self) -> None:
        chunks = [
            {"text": "first", "source": "guide", "embedding": [1, 0],
             "metadata": {"chunk_id": "c1", "section": "setup"}},
            {"text": "duplicate id", "source": "guide", "embedding": [0.99, 0.01],
             "metadata": {"chunk_id": "c1", "section": "other"}},
            {"text": "same section", "source": "guide", "embedding": [0.98, 0.02],
             "metadata": {"chunk_id": "c2", "section": "setup"}},
            {"text": "next section", "source": "guide", "embedding": [0.9, 0.1],
             "metadata": {"chunk_id": "c3", "section": "usage"}},
        ]
        self.assertEqual(
            [hit["text"] for hit in search(chunks, [1, 0], top_k=4)],
            ["first", "same section", "next section"],
        )

    def test_limits_but_does_not_collapse_long_section_parts(self) -> None:
        chunks = [
            {"text": "definition", "embedding": [1.0, 0.0], "metadata": {"source": "guide", "section": "impact", "chunk_id": "part-1"}},
            {"text": "procedure", "embedding": [0.99, 0.01], "metadata": {"source": "guide", "section": "impact", "chunk_id": "part-2"}},
            {"text": "extra", "embedding": [0.98, 0.02], "metadata": {"source": "guide", "section": "impact", "chunk_id": "part-3"}},
        ]

        hits = search(chunks, [1, 0], top_k=4)

        self.assertEqual([hit["text"] for hit in hits], ["definition", "procedure"])

    def test_legacy_chunks_do_not_collapse_by_source(self) -> None:
        chunks = [
            {"text": "one", "source": "faq.md", "embedding": [1, 0]},
            {"text": "two", "source": "faq.md", "embedding": [0.9, 0.1]},
            {"text": "one", "source": "faq.md", "embedding": [0.8, 0.2]},
        ]
        self.assertEqual([h["text"] for h in search(chunks, [1, 0])], ["one", "two"])

    def test_accepts_new_schema_fields_inside_metadata(self) -> None:
        chunks = [{
            "text": "new",
            "embedding": [1, 0],
            "metadata": {"source": "manual.md", "section": "intro", "chunk_id": "intro-1"},
        }]
        hit = search(chunks, [1, 0])[0]
        self.assertEqual(hit["chunk_id"], "intro-1")
        self.assertEqual(hit["source"], "manual.md")
        self.assertEqual(hit["section"], "intro")

    def test_invalid_vectors_and_empty_index_are_safe(self) -> None:
        invalid = [
            {"text": "nan", "embedding": [np.nan, 0]},
            {"text": "wrong dimension", "embedding": [1, 0, 0]},
            {"text": "zero", "embedding": [0, 0]},
            {"text": "missing"},
        ]
        self.assertEqual(search([], [1, 0]), [])
        self.assertEqual(search(invalid, [1, 0]), [])
        self.assertEqual(search(invalid, [np.nan, 0]), [])
        self.assertEqual(search(invalid, [0, 0]), [])

    def test_does_not_mutate_inputs(self) -> None:
        chunks = [{"text": "one", "source": "a", "embedding": [2.0, 0.0]}]
        query = np.array([3.0, 0.0])
        original_chunks = copy.deepcopy(chunks)
        original_query = query.copy()
        search(chunks, query)
        self.assertEqual(chunks, original_chunks)
        np.testing.assert_array_equal(query, original_query)


if __name__ == "__main__":
    unittest.main()
