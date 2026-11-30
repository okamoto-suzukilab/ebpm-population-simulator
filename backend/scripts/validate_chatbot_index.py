from __future__ import annotations

import glob
import json
import os
import sys

BACKEND_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if BACKEND_DIR not in sys.path:
    sys.path.insert(0, BACKEND_DIR)

from app.services.chatbot.indexing import validate_index

KNOWLEDGE_DIR = os.path.join(BACKEND_DIR, "knowledge")
INDEX_PATH = os.path.join(BACKEND_DIR, "app", "services", "chatbot", "index.json")


def main() -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    knowledge_files = {}
    for path in sorted(glob.glob(os.path.join(KNOWLEDGE_DIR, "*.md"))):
        with open(path, encoding="utf-8") as handle:
            knowledge_files[os.path.basename(path)] = handle.read()
    with open(INDEX_PATH, encoding="utf-8") as handle:
        index_data = json.load(handle)

    errors = validate_index(index_data, knowledge_files)
    if errors:
        print("チャットボット索引を再生成してください:")
        for error in errors:
            print(f"- {error}")
        return 1
    print("チャットボット索引は現在のknowledgeと一致しています。")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
