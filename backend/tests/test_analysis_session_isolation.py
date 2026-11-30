"""HTTP regression tests with independent cookie jars and real analysis calculations."""

import asyncio
import io
import json
from pathlib import Path
from types import SimpleNamespace

import httpx
import pandas as pd
import pytest

from app.main import app
from app.services.chatbot.agent import runner

WORKBOOK_PATH = Path(__file__).resolve().parents[1] / "evals/chatbot/cross_screen/fixture/読み込みデータ_最新版.xlsx"


@pytest.fixture(scope="module")
def workbooks():
    buffer = io.BytesIO()
    with pd.ExcelWriter(buffer, engine="openpyxl") as writer:
        for name, sheet in pd.read_excel(WORKBOOK_PATH, sheet_name=None).items():
            if "茨城県" in sheet.columns:
                sheet = sheet[sheet["茨城県"] != "日立市"]
            sheet.to_excel(writer, sheet_name=name, index=False)
    return WORKBOOK_PATH.read_bytes(), buffer.getvalue()


def client():
    return httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://testserver")


async def upload_and_pca(client, workbook):
    response = await client.post("/api/upload", files={"file": ("workbook.xlsx", workbook)})
    assert response.status_code == 200, response.text
    response = await client.post("/api/pca/run")
    assert response.status_code == 200, response.text
    response = await client.post("/api/pca/components", json={"n_components": 3})
    assert response.status_code == 200, response.text
    return (await client.get("/api/pca/result")).json()


async def run_analysis_through_simulation(client, workbook):
    pca = await upload_and_pca(client, workbook)
    impact = await client.post("/api/impact/analyze", json={"n_components": 3})
    assert impact.status_code == 200, impact.text
    simulation = await client.post("/api/simulation/run", json={
        "region": "水戸市", "target": "人口増減率",
        "pc_changes": [{"pc": "PC1", "mode": "deviation", "value": 10}],
    })
    assert simulation.status_code == 200, simulation.text
    return {"pca": pca, "impact": impact.json(), "simulation": simulation.json()}


class ToolThenEchoCompletions:
    def __init__(self, tool_name, tool_arguments):
        self.tool_name = tool_name
        self.tool_arguments = tool_arguments

    def create(self, *, messages, **_options):
        last = messages[-1]
        if last["role"] == "tool":
            reply = SimpleNamespace(content=json.dumps({
                "answer": last["content"], "answer_mode": "agent", "suggested_questions": [],
            }, ensure_ascii=False), tool_calls=None)
        else:
            call = SimpleNamespace(id=f"call-{self.tool_name}", function=SimpleNamespace(
                name=self.tool_name, arguments=json.dumps(self.tool_arguments, ensure_ascii=False),
            ))
            reply = SimpleNamespace(content=None, tool_calls=[call])
        return SimpleNamespace(choices=[SimpleNamespace(message=reply)], usage=None)


def stub_chat(monkeypatch, tool, arguments):
    monkeypatch.setenv("CHATBOT_AGENT_ENABLED", "true")
    monkeypatch.setenv("LLMOPS_TRACING_ENABLED", "false")
    monkeypatch.setattr(runner, "OpenAI", lambda api_key: SimpleNamespace(
        chat=SimpleNamespace(completions=ToolThenEchoCompletions(tool, arguments)),
    ))


async def chat(client):
    response = await client.post("/api/chat", json={
        "api_key": "dummy", "message": "日立市のPC1の得点と分析状態は？",
        "ui_context": {"screen": "pca", "region": "日立市"},
    })
    assert response.status_code == 200, response.text
    return json.loads(response.json()["answer"])


def test_concurrent_sessions_keep_their_own_pca_impact_and_simulation_results(workbooks):
    async def exercise():
        async with client() as baseline_a, client() as baseline_b:
            expected_a = await run_analysis_through_simulation(baseline_a, workbooks[0])
            expected_b = await run_analysis_through_simulation(baseline_b, workbooks[1])
        for key in ("pca", "impact", "simulation"):
            assert expected_a[key] != expected_b[key]
        assert "日立市" in expected_a["pca"]["regions"]
        assert "日立市" not in expected_b["pca"]["regions"]
        async with client() as a, client() as b:
            actual_a, actual_b = await asyncio.gather(
                run_analysis_through_simulation(a, workbooks[0]),
                run_analysis_through_simulation(b, workbooks[1]),
            )
            assert actual_a == expected_a
            assert actual_b == expected_b
            assert (await a.get("/api/pca/result")).json() == expected_a["pca"]
            assert (await b.get("/api/pca/result")).json() == expected_b["pca"]
    asyncio.run(exercise())


def test_concurrent_chats_answer_from_each_sessions_own_workbook(workbooks, monkeypatch):
    stub_chat(monkeypatch, "get_pca_region_scores", {"region": "日立市", "component": 1})

    async def exercise():
        async with client() as a, client() as b:
            await upload_and_pca(a, workbooks[0])
            expected = (await a.get("/api/pca/deviation", params={"region": "日立市"})).json()["selected"][0]
            await upload_and_pca(b, workbooks[1])
            answer_a, answer_b = await asyncio.gather(chat(a), chat(b))
            assert answer_a["data"]["deviation_score"] == expected
            assert "見つかりません" in json.dumps(answer_b, ensure_ascii=False)
            assert "deviation_score" not in json.dumps(answer_b)
    asyncio.run(exercise())


def test_reupload_clears_only_own_derived_state(workbooks, monkeypatch):
    stub_chat(monkeypatch, "describe_analysis_state", {})

    async def exercise():
        async with client() as a, client() as b:
            await run_analysis_through_simulation(a, workbooks[0])
            expected_b = await run_analysis_through_simulation(b, workbooks[1])
            response = await a.post("/api/upload", files={"file": ("workbook.xlsx", workbooks[0])})
            assert response.status_code == 200
            assert (await a.get("/api/pca/result")).status_code == 404
            assert (await b.get("/api/pca/result")).json() == expected_b["pca"]
            answer_a, answer_b = await asyncio.gather(chat(a), chat(b))
            for key in ("pca_ready", "impact_ready", "simulation_ready"):
                assert answer_a["data"][key] is False
                assert answer_b["data"][key] is True
            assert answer_a["data"]["data_loaded"] is True
            assert answer_b["data"]["data_loaded"] is True
    asyncio.run(exercise())
