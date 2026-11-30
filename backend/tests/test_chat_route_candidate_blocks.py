from unittest.mock import patch

import pytest
from fastapi.testclient import TestClient

from app.main import app


@pytest.mark.parametrize("blocks", [
    [{"id": "pca.mixing_ratio", "name": "混合比率", "conditions": {}, "reason": "visible"}],
    "broken", None, {}, [None, {"id": 1}],
])
def test_chat_route_passes_even_malformed_candidate_blocks_without_422(blocks):
    expected = {"answer": "説明します。", "answer_mode": "agent"}
    with (
        TestClient(app) as client,
        patch("app.api.routes.chat.generate_chat_answer", return_value=expected) as generate,
    ):
        response = client.post("/api/chat", json={"api_key": "test", "message": "この結果は？",
                                                "ui_context": {"screen": "pca", "candidate_blocks": blocks}})
    assert response.status_code == 200
    assert response.json() == expected
    assert generate.call_args.kwargs["ui_context"]["candidate_blocks"] == blocks

@pytest.mark.parametrize("value", [True, False, "true", 1, None])
@pytest.mark.parametrize("count", [1, 2])
def test_route_normalizes_tied(value, count):
    blocks = [{"id": str(i), "name": "図", "conditions": {}, "reason": "visible"} for i in range(count)]
    with TestClient(app) as client, patch("app.api.routes.chat.generate_chat_answer", return_value={"answer": "説明"}) as generate:
        response = client.post("/api/chat", json={"api_key": "test", "message": "結果", "ui_context": {"candidate_blocks": blocks, "candidate_blocks_tied": value}})
    assert response.status_code == 200
    assert generate.call_args.kwargs["ui_context"]["candidate_blocks_tied"] is (value is True and count == 2)
