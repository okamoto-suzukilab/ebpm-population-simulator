from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.testclient import TestClient
import pytest

from app.analysis_session_middleware import AnalysisSessionMiddleware, is_secure_session_cookie_enabled
from app.demo_hosting import configure_demo_access, mount_frontend
from app.services.analysis_session import InMemorySessionStateStore, resolve_current_session_id


@pytest.fixture
def session_app(tmp_path, request):
    now = [0.0]
    store = InMemorySessionStateStore(ttl_seconds=10, clock=lambda: now[0])
    app = FastAPI()
    app.add_middleware(AnalysisSessionMiddleware, store=store,
                       is_cookie_secure=getattr(request, "param", False))
    app.add_middleware(CORSMiddleware, allow_origins=["http://localhost:5173"],
                       allow_credentials=True, allow_methods=["*"], allow_headers=["*"])

    @app.get("/api/health")
    def health():
        return {"status": "healthy"}

    @app.post("/api/example")
    def example():
        return {"session_id": resolve_current_session_id()}

    @app.post("/api/slow-write")
    def slow_write():
        now[0] += 11
        store.purge_expired()
        store.write(resolve_current_session_id(), "key", 1)
        return {}

    (tmp_path / "assets").mkdir()
    (tmp_path / "assets/app.js").write_text("// test", encoding="utf-8")
    (tmp_path / "index.html").write_text("<h1>test</h1>", encoding="utf-8")
    mount_frontend(app, str(tmp_path))
    return app, store, now


def test_api_response_sets_http_only_lax_session_cookie(session_app):
    app, store, _ = session_app
    with TestClient(app) as client:
        response = client.post("/api/example")
    header = response.headers["set-cookie"]
    for attribute in ("ebpm_session=", "HttpOnly", "SameSite=Lax", "Path=/", "Max-Age=10"):
        assert attribute in header
    assert "Secure" not in header
    assert store.exists(response.json()["session_id"])


@pytest.mark.parametrize("session_app", [True], indirect=True)
def test_secure_attribute_is_added_only_when_enabled(session_app, monkeypatch):
    app, store, _ = session_app
    with TestClient(app, base_url="https://testserver") as client:
        first = client.post("/api/example")
        second = client.post("/api/example")
    assert "Secure" in first.headers["set-cookie"]
    assert first.json() == second.json()
    monkeypatch.delenv("SESSION_COOKIE_SECURE", raising=False)
    assert not is_secure_session_cookie_enabled()
    monkeypatch.setenv("SESSION_COOKIE_SECURE", "true")
    assert is_secure_session_cookie_enabled()


def test_returning_cookie_keeps_same_session_and_refreshes_max_age(session_app):
    app, store, now = session_app
    with TestClient(app) as client:
        first = client.post("/api/example")
        now[0] = 9
        second = client.post("/api/example")
        now[0] = 18
        assert store.exists(first.json()["session_id"])
    assert second.json() == first.json()
    assert "Max-Age=10" in second.headers["set-cookie"]


def test_unknown_session_id_is_replaced_with_new_id(session_app):
    app, store, _ = session_app
    with TestClient(app, cookies={"ebpm_session": "forged"}) as client:
        response = client.post("/api/example")
    assert response.json()["session_id"] != "forged"
    assert not store.exists("forged")


def test_expired_session_id_is_replaced_and_purged(session_app):
    app, store, now = session_app
    with TestClient(app) as client:
        first = client.post("/api/example").json()["session_id"]
        store.write(first, "key", 1)
        now[0] = 11
        second = client.post("/api/example").json()["session_id"]
    assert first != second
    assert not store.exists(first)
    assert store.read(first, "key") is None
    assert store.read(second, "key") is None


def test_session_expiring_during_request_is_not_resurrected(session_app):
    app, store, _ = session_app
    with TestClient(app, raise_server_exceptions=False) as client:
        first = client.post("/api/example").json()["session_id"]
        assert client.post("/api/slow-write").status_code == 500
        second = client.post("/api/example").json()["session_id"]
    assert first != second
    assert not store.exists(first)


def test_health_static_assets_and_spa_do_not_create_sessions(session_app):
    app, store, _ = session_app
    with TestClient(app) as client:
        for path in ("/api/health", "/assets/app.js", "/", "/pca"):
            response = client.get(path)
            assert response.status_code == 200
            assert "set-cookie" not in response.headers
    assert len(store._records) == 0


def test_unauthenticated_request_does_not_create_session(session_app, monkeypatch):
    app, store, _ = session_app
    monkeypatch.setenv("DEMO_ACCESS_ENABLED", "true")
    monkeypatch.setenv("DEMO_ACCESS_USERNAME", "user")
    monkeypatch.setenv("DEMO_ACCESS_PASSWORD", "pass")
    assert configure_demo_access(app)
    with TestClient(app) as client:
        response = client.post("/api/example")
        assert response.status_code == 401
        assert "set-cookie" not in response.headers
        assert len(store._records) == 0
        assert "set-cookie" not in client.get("/api/health").headers
        authenticated = client.post("/api/example", auth=("user", "pass"))
        assert authenticated.status_code == 200
        assert "set-cookie" in authenticated.headers


def test_cors_preflight_does_not_create_session(session_app):
    app, store, _ = session_app
    with TestClient(app) as client:
        response = client.options("/api/example", headers={
            "Origin": "http://localhost:5173", "Access-Control-Request-Method": "POST",
        })
    assert response.status_code == 200
    assert response.headers["access-control-allow-credentials"] == "true"
    assert "set-cookie" not in response.headers
    assert len(store._records) == 0

def test_authenticated_cors_preflight_does_not_create_session(session_app, monkeypatch):
    app, store, _ = session_app
    monkeypatch.setenv("DEMO_ACCESS_ENABLED", "true")
    monkeypatch.setenv("DEMO_ACCESS_USERNAME", "user")
    monkeypatch.setenv("DEMO_ACCESS_PASSWORD", "pass")
    configure_demo_access(app)
    with TestClient(app) as client:
        headers = {"Origin": "http://localhost:5173", "Access-Control-Request-Method": "POST"}
        denied = client.options("/api/example", headers=headers)
        assert denied.status_code == 401
        response = client.options("/api/example", headers=headers, auth=("user", "pass"))
    assert response.status_code == 200
    assert "set-cookie" not in response.headers
    assert len(store._records) == 0


def test_session_context_is_restored_after_response_and_exception(session_app):
    import asyncio
    import contextvars
    import httpx

    app, _, _ = session_app

    @app.post("/api/failure")
    def fail():
        resolve_current_session_id()
        raise ValueError("test failure")

    async def exercise():
        transport = httpx.ASGITransport(app=app, raise_app_exceptions=False)
        async with httpx.AsyncClient(transport=transport, base_url="http://testserver") as client:
            for path, status in (("/api/example", 200), ("/api/failure", 500)):
                assert (await client.post(path)).status_code == status
                with pytest.raises(RuntimeError):
                    resolve_current_session_id()

    contextvars.Context().run(asyncio.run, exercise())


def test_session_cookie_does_not_replace_other_response_cookies(session_app):
    from fastapi import Response

    app, _, _ = session_app

    @app.post("/api/other-cookie")
    def other_cookie(response: Response):
        response.set_cookie("other", "value")
        return {}

    with TestClient(app) as client:
        response = client.post("/api/other-cookie")
    assert len(response.headers.get_list("set-cookie")) == 2
    assert response.cookies["other"] == "value"
    assert response.cookies["ebpm_session"]


@pytest.mark.parametrize("origin, status, allowed_origin", [
    ("http://localhost:5173", 200, "http://localhost:5173"),
    ("http://127.0.0.1:5173", 400, None),
])
def test_application_upload_preflight_allows_only_documented_dev_origin(
    origin, status, allowed_origin, monkeypatch,
):
    from unittest.mock import Mock
    from app.main import app
    from app.services.analysis_session import session_state_store

    create_session = Mock(wraps=session_state_store.create_session)
    monkeypatch.setattr(session_state_store, "create_session", create_session)
    with TestClient(app) as client:
        response = client.options("/api/upload", headers={
            "Origin": origin,
            "Access-Control-Request-Method": "POST",
            "Access-Control-Request-Headers": "content-type",
        })
    assert response.status_code == status
    assert response.headers.get("access-control-allow-origin") == allowed_origin
    assert response.headers["access-control-allow-credentials"] == "true"
    assert "set-cookie" not in response.headers
    create_session.assert_not_called()
