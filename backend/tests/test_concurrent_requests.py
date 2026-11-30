import asyncio
import threading
import time
from unittest.mock import patch

import httpx

from app.api.routes import overview as overview_route
from app.api.routes import summary as summary_route
from app.main import app

LLM_CALL_SECONDS = 1.0
OVERVIEW_CALCULATION_SECONDS = 0.1
# LLM 呼び出しの半分を上限にするのは、遅い CI でも「LLM の完了を待たずに応答した」
# ことだけを安定して判定するため。実測は修正後 0.1 秒前後、修正前 1.0 秒以上。
RESPONSE_LIMIT_SECONDS = LLM_CALL_SECONDS / 2


async def wait_until_set(event: threading.Event) -> None:
    while not event.is_set():
        await asyncio.sleep(0.01)


def test_health_and_overview_respond_before_summary_llm_call_finishes():
    has_started_llm_call = threading.Event()

    def sleep_like_llm_call(**_kwargs):
        has_started_llm_call.set()
        time.sleep(LLM_CALL_SECONDS)
        return "まとめの本文"

    def sleep_like_overview_calculation(_dataframe):
        time.sleep(OVERVIEW_CALCULATION_SECONDS)
        return {"regions": ["水戸市"]}

    async def request_during_llm_call():
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://testserver") as client:
            started_at = time.perf_counter()
            summary_task = asyncio.create_task(
                client.post(
                    "/api/summary/explain",
                    json={"api_key": "dummy", "overview_text": "現状把握の説明"},
                )
            )
            await asyncio.wait_for(wait_until_set(has_started_llm_call), timeout=5)
            health = await client.get("/api/health")
            overview = await client.get("/api/overview/options")
            elapsed_seconds = time.perf_counter() - started_at
            summary = await summary_task
            return summary, health, overview, elapsed_seconds

    with (
        patch.object(summary_route, "generate_summary", side_effect=sleep_like_llm_call),
        patch.object(overview_route, "get_stored_dataframe", return_value=object()),
        patch.object(
            overview_route, "build_overview_dataset", side_effect=sleep_like_overview_calculation
        ),
    ):
        summary, health, overview, elapsed_seconds = asyncio.run(request_during_llm_call())

    assert summary.json() == {"explanation": "まとめの本文"}
    assert health.status_code == 200
    assert overview.json() == {"regions": ["水戸市"]}
    assert elapsed_seconds < RESPONSE_LIMIT_SECONDS
