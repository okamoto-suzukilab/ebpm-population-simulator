import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from app.demo_hosting import configure_demo_access, mount_frontend


@pytest.fixture
def demo(tmp_path, monkeypatch):
    monkeypatch.setenv("DEMO_ACCESS_ENABLED", "true")
    monkeypatch.setenv("DEMO_ACCESS_USERNAME", "presenter")
    monkeypatch.setenv("DEMO_ACCESS_PASSWORD", "test-only-password")
    app = FastAPI()

    @app.get("/api/health")
    def health():
        return {"status": "healthy"}

    @app.post("/api/example")
    def example():
        return {"ok": True}

    configure_demo_access(app)
    root = tmp_path / "dist"
    root.mkdir()
    (root / "index.html").write_text("<html>demo</html>")
    (root / "assets").mkdir()
    (root / "assets" / "app.js").write_text("demo")
    secret = tmp_path / "secret.txt"
    secret.write_text("private sentinel")
    (root / "leak.txt").symlink_to(secret)
    mount_frontend(app, str(root))
    return TestClient(app)


def test_health_is_public_but_ui_docs_assets_and_api_require_auth(demo):
    assert demo.get("/api/health").json() == {"status": "healthy"}
    for path in ["/", "/pca", "/docs", "/openapi.json", "/assets/app.js"]:
        response = demo.get(path)
        assert response.status_code == 401
        assert "Basic" in response.headers["www-authenticate"]
    assert demo.post("/api/example").status_code == 401


@pytest.mark.parametrize("authorization", ["Basic !!!", "Bearer test", "Basic /w=="])
def test_malformed_credentials_are_rejected(demo, authorization):
    assert demo.get("/", headers={"Authorization": authorization}).status_code == 401


def test_authenticated_deep_links_and_api_work_without_exposing_files(demo):
    demo.auth = ("presenter", "test-only-password")
    assert demo.get("/pca").text == "<html>demo</html>"
    assert demo.post("/api/example").json() == {"ok": True}
    assert demo.get("/assets/app.js").status_code == 200
    for path in ["/api/missing", "/assets/missing.js", "/missing.png", "/leak.txt", "/%2e%2e/secret.txt"]:
        assert demo.get(path).status_code == 404


def test_wrong_password_is_rejected(demo):
    assert demo.get("/", auth=("presenter", "wrong")).status_code == 401


def test_enabled_access_requires_credentials(monkeypatch):
    monkeypatch.setenv("DEMO_ACCESS_ENABLED", "true")
    monkeypatch.delenv("DEMO_ACCESS_USERNAME", raising=False)
    monkeypatch.delenv("DEMO_ACCESS_PASSWORD", raising=False)
    with pytest.raises(RuntimeError, match="credentials"):
        configure_demo_access(FastAPI())


def test_local_default_does_not_enable_auth(monkeypatch):
    monkeypatch.delenv("DEMO_ACCESS_ENABLED", raising=False)
    assert configure_demo_access(FastAPI()) is False
