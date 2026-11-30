import base64
import binascii
import os
import secrets
from pathlib import Path

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles


def configure_demo_access(app: FastAPI) -> bool:
    enabled = os.environ.get("DEMO_ACCESS_ENABLED", "false").lower() in {"true", "1", "yes"}
    if not enabled:
        return False
    username = os.environ.get("DEMO_ACCESS_USERNAME", "")
    password = os.environ.get("DEMO_ACCESS_PASSWORD", "")
    if not username or not password:
        raise RuntimeError("Demo access credentials must be configured")

    @app.middleware("http")
    async def authorize_demo(request: Request, call_next):
        if request.url.path == "/api/health" and request.method == "GET":
            return await call_next(request)
        supplied_username, supplied_password = b"", b""
        try:
            scheme, encoded = request.headers.get("authorization", "").split(" ", 1)
            if scheme.lower() == "basic":
                supplied_username, supplied_password = base64.b64decode(encoded, validate=True).split(b":", 1)
        except (ValueError, binascii.Error):
            pass
        valid_username = secrets.compare_digest(supplied_username, username.encode("utf-8"))
        valid_password = secrets.compare_digest(supplied_password, password.encode("utf-8"))
        if not (valid_username and valid_password):
            return JSONResponse({"detail": "Authentication required"}, status_code=401,
                                headers={"WWW-Authenticate": 'Basic realm="EBPM demo", charset="UTF-8"',
                                         "Cache-Control": "no-store"})
        response = await call_next(request)
        response.headers["Cache-Control"] = "no-store"
        return response

    return True


def mount_frontend(app: FastAPI, directory: str) -> None:
    root = Path(directory).resolve()
    if not root.is_dir():
        return
    if (root / "assets").is_dir():
        app.mount("/assets", StaticFiles(directory=root / "assets"), name="assets")

    @app.get("/{full_path:path}", include_in_schema=False)
    async def serve_frontend(full_path: str):
        if full_path == "api" or full_path.startswith("api/"):
            raise HTTPException(status_code=404)
        candidate = (root / full_path).resolve()
        if not candidate.is_relative_to(root):
            raise HTTPException(status_code=404)
        if candidate.is_file():
            return FileResponse(candidate)
        if full_path not in {"", "overview", "pca", "impact", "twodmap", "simulation", "summary"}:
            raise HTTPException(status_code=404)
        return FileResponse(root / "index.html")
