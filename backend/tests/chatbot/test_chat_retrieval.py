from __future__ import annotations

import json
import os
import unittest
from types import SimpleNamespace
from unittest.mock import mock_open, patch

import numpy as np

from app.services.chatbot import chat


class ChatRetrievalIntegrationTest(unittest.TestCase):
    def setUp(self) -> None:
        flag = patch.dict(os.environ, {"CHATBOT_AGENT_ENABLED": "false"})
        flag.start()
        self.addCleanup(flag.stop)

    def test_search_returns_relevant_legacy_chunk(self) -> None:
        chunks = [
            {"source": "a.md", "text": "relevant", "embedding": [1.0, 0.0]},
            {"source": "b.md", "text": "opposite", "embedding": [-1.0, 0.0]},
        ]
        with patch.object(chat, "_load_index", return_value=chunks):
            hits = chat._search(np.asarray([1.0, 0.0], dtype=np.float32))

        self.assertEqual([hit["text"] for hit in hits], ["relevant"])
        self.assertIn("similarity", hits[0])

    def test_search_returns_no_evidence_below_threshold(self) -> None:
        chunks = [{"source": "a.md", "text": "unrelated", "embedding": [0.0, 1.0]}]
        with patch.object(chat, "_load_index", return_value=chunks):
            self.assertEqual(chat._search(np.asarray([1.0, 0.0], dtype=np.float32)), [])

    def test_search_skips_invalid_index_records_through_production_path(self) -> None:
        data = {
            "chunks": [
                {"source": "missing.md", "text": "missing embedding"},
                {"source": "bad.md", "text": "bad dimension", "embedding": [1.0, 0.0, 0.0]},
                {"source": "valid.md", "text": "valid", "embedding": [1.0, 0.0]},
            ]
        }
        chat._load_index.cache_clear()
        try:
            with (
                patch.object(chat, "_index_path", return_value="index.json"),
                patch.object(chat.os.path, "exists", return_value=True),
                patch("builtins.open", mock_open(read_data=json.dumps(data))),
            ):
                hits = chat._search(np.asarray([1.0, 0.0], dtype=np.float32))
        finally:
            chat._load_index.cache_clear()

        self.assertEqual([hit["source"] for hit in hits], ["valid.md"])

    def test_answer_generation_accepts_metadata_schema_hits(self) -> None:
        chunks = [{
            "text": "操作説明",
            "embedding": [1.0, 0.0],
            "metadata": {"source": "manual.md", "section": "操作", "chunk_id": "operation-1"},
        }]
        response = SimpleNamespace(
            choices=[SimpleNamespace(message=SimpleNamespace(content="回答です。"))]
        )
        client = SimpleNamespace(
            chat=SimpleNamespace(
                completions=SimpleNamespace(create=lambda **_: response)
            )
        )
        with (
            patch.object(chat, "OpenAI", return_value=client),
            patch.object(chat, "_embed_query", return_value=np.asarray([1.0, 0.0], dtype=np.float32)),
            patch.object(chat, "_load_index", return_value=chunks),
        ):
            result = chat.generate_chat_answer("test-key", "操作方法は？")

        self.assertEqual(result["answer"], "回答です。")
        self.assertEqual(result["sources"], ["manual.md"])
        self.assertEqual(result["citations"], [])
        self.assertEqual(result["caveats"], [])
        self.assertEqual(result["answer_mode"], "manual/how_to")


    def test_tab_role_question_names_the_open_screen_and_widens_retrieval(self) -> None:
        chunks = [{
            "text": "各タブの使い方 > (3) 主成分分析\n\n多数の指標を主成分に要約します。",
            "embedding": [1.0, 0.0],
            "source": "02_各タブの使い方.md",
            "section": "各タブの使い方 > (3) 主成分分析",
        }]
        recorded: dict[str, object] = {}

        def record_completion(**kwargs):
            recorded["system"] = kwargs["messages"][0]["content"]
            return SimpleNamespace(
                choices=[SimpleNamespace(message=SimpleNamespace(content="要約する画面です。"))]
            )

        client = SimpleNamespace(
            chat=SimpleNamespace(completions=SimpleNamespace(create=record_completion))
        )

        def record_embedding(_client, text):
            recorded["query"] = text
            return np.asarray([1.0, 0.0], dtype=np.float32)

        def record_search(query_vec, top_k=chat.TOP_K):
            recorded["top_k"] = top_k
            return chunks

        with (
            patch.object(chat, "OpenAI", return_value=client),
            patch.object(chat, "_embed_query", record_embedding),
            patch.object(chat, "_search", record_search),
        ):
            result = chat.generate_chat_answer(
                "test-key",
                "このタブの役割を教えて",
                ui_context={"screen": "pca"},
            )

        self.assertEqual(result["answer_mode"], "manual/how_to")
        self.assertEqual(recorded["query"], "主成分分析タブ このタブの役割を教えて")
        self.assertEqual(recorded["top_k"], chat.MANUAL_TOP_K)
        self.assertIn("(3)主成分分析", recorded["system"])


if __name__ == "__main__":
    unittest.main()
