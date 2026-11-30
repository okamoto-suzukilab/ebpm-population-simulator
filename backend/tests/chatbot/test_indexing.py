from __future__ import annotations

import unittest

from app.services.chatbot.indexing import (
    build_index_manifest,
    chunk_markdown,
    knowledge_file_hashes,
    split_markdown_sections,
    validate_index,
)


class MarkdownSectionTest(unittest.TestCase):
    def test_empty_markdown_has_no_sections_or_chunks(self) -> None:
        self.assertEqual(split_markdown_sections(" \n\n"), ())
        self.assertEqual(chunk_markdown("empty.md", ""), [])

    def test_preserves_preamble_and_japanese_heading_hierarchy(self) -> None:
        sections = split_markdown_sections(
            "はじめに\n\n# 分析結果\n概要です。\n## 主成分分析\n結果です。"
        )

        self.assertEqual(sections[0].heading_path, ())
        self.assertEqual(sections[0].body, "はじめに")
        self.assertEqual(sections[1].heading_path, ("分析結果",))
        self.assertEqual(sections[2].heading_path, ("分析結果", "主成分分析"))

    def test_heading_without_body_is_retained(self) -> None:
        sections = split_markdown_sections("# 空の章\n## 次の章\n本文")

        self.assertEqual(len(sections), 2)
        self.assertEqual(sections[0].heading, "空の章")
        self.assertEqual(sections[0].body, "")


class MarkdownChunkTest(unittest.TestCase):
    def test_heading_without_body_produces_no_chunk(self) -> None:
        chunks = chunk_markdown("manual.md", "# 各タブの使い方\n## (1) データ読み込み\n本文です。")

        self.assertEqual([chunk["section"] for chunk in chunks], ["各タブの使い方 > (1) データ読み込み"])

    def test_section_at_size_boundary_is_not_split(self) -> None:
        text = "# 見出し\n" + ("あ" * 10)
        expected = "見出し\n\n" + ("あ" * 10)

        chunks = chunk_markdown("guide.md", text, max_chars=len(expected), overlap=3)

        self.assertEqual(len(chunks), 1)
        self.assertEqual(chunks[0]["text"], expected)
        self.assertEqual(chunks[0]["section"], "見出し")

    def test_only_long_section_is_split_with_overlap_and_heading_context(self) -> None:
        chunks = chunk_markdown(
            "guide.md",
            "# 短い章\n短文\n# 長い章\nABCDEFGHIJKLMNO",
            max_chars=12,
            overlap=2,
        )

        short = [chunk for chunk in chunks if chunk["heading"] == "短い章"]
        long = [chunk for chunk in chunks if chunk["heading"] == "長い章"]
        self.assertEqual(len(short), 1)
        self.assertGreater(len(long), 1)
        self.assertTrue(all(str(chunk["text"]).startswith("長い章\n\n") for chunk in long))
        first_body = str(long[0]["text"]).split("\n\n", 1)[1]
        second_body = str(long[1]["text"]).split("\n\n", 1)[1]
        self.assertEqual(first_body[-2:], second_body[:2])
        self.assertTrue(all(len(str(chunk["text"])) <= 12 for chunk in chunks))

    def test_same_input_has_stable_ids(self) -> None:
        text = "# 手順\n一、準備する。\n二、実行する。"
        first = chunk_markdown("manual.md", text, max_chars=14, overlap=2)
        second = chunk_markdown("manual.md", text, max_chars=14, overlap=2)

        self.assertEqual(first, second)
        self.assertEqual(
            [chunk["chunk_id"] for chunk in first],
            [chunk["chunk_id"] for chunk in second],
        )

    def test_rejects_invalid_boundaries(self) -> None:
        with self.assertRaises(ValueError):
            chunk_markdown("guide.md", "本文", max_chars=0)
        with self.assertRaises(ValueError):
            chunk_markdown("guide.md", "本文", max_chars=10, overlap=10)


class IndexManifestTest(unittest.TestCase):
    def test_hashes_are_newline_normalised_and_source_sorted(self) -> None:
        windows = knowledge_file_hashes({"b.md": "本文\r\n", "a.md": "説明"})
        unix = knowledge_file_hashes({"a.md": "説明", "b.md": "本文\n"})

        self.assertEqual(windows, unix)
        self.assertEqual(list(windows), ["a.md", "b.md"])

    def test_manifest_contains_versions_model_hashes_and_is_deterministic(self) -> None:
        files = {"利用方法.md": "# 利用方法\n操作します。"}
        chunks = chunk_markdown("利用方法.md", files["利用方法.md"])

        first = build_index_manifest(files, chunks, embedding_model="embedding-test")
        second = build_index_manifest(files, chunks, embedding_model="embedding-test")

        self.assertEqual(first, second)
        self.assertEqual(first["index_version"], "2")
        self.assertEqual(first["chunker_version"], "heading-v1")
        self.assertEqual(first["embedding_model"], "embedding-test")
        self.assertIn("利用方法.md", first["knowledge_files"])
        self.assertEqual(first["chunk_count"], 1)

    def test_validation_detects_changed_knowledge(self) -> None:
        files = {"guide.md": "# 手順\n実行する。"}
        chunks = chunk_markdown("guide.md", files["guide.md"])
        manifest = build_index_manifest(files, chunks, embedding_model="embedding-test")
        index_data = {"manifest": manifest, "chunks": chunks}

        self.assertEqual(validate_index(index_data, files), [])
        errors = validate_index(index_data, {"guide.md": "# 手順\n変更した。"})
        self.assertTrue(any("knowledge_files" in error for error in errors))


if __name__ == "__main__":
    unittest.main()
