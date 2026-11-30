from __future__ import annotations

import glob
import json
import os
import sys

from openai import OpenAI

BACKEND_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if BACKEND_DIR not in sys.path:
    sys.path.insert(0, BACKEND_DIR)

from app.services.chatbot.indexing import build_index_manifest, chunk_markdown

EMBED_MODEL = "text-embedding-3-small"
CHUNK_SIZE = 600
CHUNK_OVERLAP = 100
BATCH = 100

HERE = os.path.dirname(os.path.abspath(__file__))
KNOWLEDGE_DIR = os.path.join(HERE, "..", "knowledge")
OUT_PATH = os.path.join(HERE, "..", "app", "services", "chatbot", "index.json")

def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    if hasattr(sys.stderr, "reconfigure"):
        sys.stderr.reconfigure(encoding="utf-8")
    api_key = os.environ.get("OPENAI_API_KEY") or (sys.argv[1] if len(sys.argv) > 1 else "")
    if not api_key:
        print("OpenAI APIキーが必要です。環境変数OPENAI_API_KEYに設定するか、コマンドライン引数で指定してください。")
        return

    client = OpenAI(api_key=api_key)

    records: list[dict] = []
    knowledge_files: dict[str, str] = {}
    for path in sorted(glob.glob(os.path.join(KNOWLEDGE_DIR, "*.md"))):
        source = os.path.basename(path)
        with open(path, encoding="utf-8") as f:
            text = f.read()
        knowledge_files[source] = text
        records.extend(
            chunk_markdown(source, text, max_chars=CHUNK_SIZE, overlap=CHUNK_OVERLAP)
        )

    if not records:
        print("知識ベースが空です。knowledgeディレクトリにMarkdownファイルを配置してください。")
        return
    
    print(f"{len(records)}チャンクを処理中...")
    texts = [r["text"] for r in records]
    embeddings: list[list[float]] = []
    for i in range(0, len(texts), BATCH):
        batch = texts[i:i+BATCH]
        resp = client.embeddings.create(model=EMBED_MODEL, input=batch)
        embeddings.extend(e.embedding for e in resp.data)

    for r, emb in zip(records, embeddings):
        r["embedding"] = emb

    manifest = build_index_manifest(
        knowledge_files,
        records,
        embedding_model=EMBED_MODEL,
    )
    os.makedirs(os.path.dirname(OUT_PATH), exist_ok=True)
    with open(OUT_PATH, "w", encoding="utf-8") as f:
        json.dump(
            {"model": EMBED_MODEL, "manifest": manifest, "chunks": records},
            f,
            ensure_ascii=False,
        )

    print(f"完了： {OUT_PATH} {len(records)}チャンクを保存しました。")

if __name__ == "__main__":
    main()
