import pytest

from app.services.analysis_session import InMemorySessionStateStore, SessionNotFoundError


@pytest.fixture(params=["in_memory", "postgres"])
def session_store(request):
    if request.param == "in_memory":
        clock = [0.0]
        store = InMemorySessionStateStore(ttl_seconds=10, clock=lambda: clock[0])

        def advance(seconds):
            clock[0] += seconds
    else:
        url = request.getfixturevalue("postgres_database_url")
        import psycopg
        from app.services.postgres_session_state_store import PostgresSessionStateStore

        store = PostgresSessionStateStore.open(url, ttl_seconds=10)

        def advance(seconds):
            with psycopg.connect(url, autocommit=True) as conn:
                conn.execute("UPDATE sessions SET created_at = created_at - make_interval(secs => %s::double precision), "
                             "last_accessed_at = last_accessed_at - make_interval(secs => %s::double precision)",
                             (seconds, seconds))
    try:
        yield store, advance
    finally:
        if request.param == "postgres":
            store.close()


@pytest.mark.parametrize("value", [{"日本語": [1, 2.5, True, None]}, b"\x00binary", None])
def test_values_roundtrip_without_cross_session_leakage(session_store, value):
    store, _ = session_store
    first, second = store.create_session(), store.create_session()
    assert store.exists(first)
    store.write(first, "value", value)
    assert store.read(first, "value") == value
    assert store.read(second, "value") is None
    store.write(first, "value", b"replacement")
    assert store.read(first, "value") == b"replacement"
    store.delete_keys(first, iter(["value"]))
    store.delete_keys(first, [])
    assert store.read(first, "value") is None


def test_expiry_purges_values_without_resurrecting_session(session_store):
    store, advance = session_store
    session = store.create_session()
    store.write(session, "value", 1)
    advance(9)
    assert store.exists(session)
    advance(11)
    assert not store.exists(session)
    assert store.purge_expired() == 1
    assert store.purge_expired() == 0
    assert store.read(session, "value") is None
    with pytest.raises(SessionNotFoundError):
        store.write(session, "value", 2)
    assert not store.exists(session)


def test_touch_extends_lifetime(session_store):
    store, advance = session_store
    session = store.create_session()
    advance(9)
    store.touch(session)
    advance(9)
    assert store.exists(session)


def test_missing_session_write_fails(session_store):
    store, _ = session_store
    with pytest.raises(SessionNotFoundError):
        store.write("missing", "value", 1)
    store.touch("missing")
    store.delete_keys("missing", ["value"])


def test_http_session_store_operations_run_outside_event_loop():
    import threading
    from starlette.applications import Starlette
    from starlette.responses import JSONResponse
    from starlette.routing import Route
    from starlette.testclient import TestClient
    from app.analysis_session_middleware import AnalysisSessionMiddleware

    worker_threads = []

    class RecordingStore(InMemorySessionStateStore):
        def create_session(self):
            worker_threads.append(threading.get_ident())
            return super().create_session()

        def exists(self, session_id):
            worker_threads.append(threading.get_ident())
            return super().exists(session_id)

    async def endpoint(request):
        return JSONResponse({"loop_thread": threading.get_ident()})

    app = Starlette(routes=[Route("/api/state", endpoint)])
    app.add_middleware(AnalysisSessionMiddleware, store=RecordingStore(ttl_seconds=10), is_cookie_secure=False)
    with TestClient(app) as client:
        first = client.get("/api/state")
        second = client.get("/api/state")
    assert first.status_code == second.status_code == 200
    assert len(worker_threads) == 2
    assert all(worker != first.json()["loop_thread"] for worker in worker_threads)
    assert first.json()["loop_thread"] == second.json()["loop_thread"]
