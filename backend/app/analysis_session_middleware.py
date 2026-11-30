import http.cookies
import os

import anyio

from starlette.datastructures import MutableHeaders
from starlette.requests import HTTPConnection
from starlette.types import ASGIApp, Message, Receive, Scope, Send

from app.services.analysis_session import SessionStateStore, use_session

SESSION_COOKIE_NAME = "ebpm_session"
_SESSIONLESS_API_PATHS = frozenset({"/api/health"})


def is_secure_session_cookie_enabled() -> bool:
    return os.environ.get("SESSION_COOKIE_SECURE", "false").strip().lower() in {"true", "1", "yes"}


def _needs_session(path: str) -> bool:
    return path.startswith("/api/") and path not in _SESSIONLESS_API_PATHS


class AnalysisSessionMiddleware:
    # BaseHTTPMiddleware（@app.middleware）で書かないのは、contextvars の伝播に既知の制限があり、
    # 後続の pure ASGI ミドルウェアの contextvars まで乱しうるため
    # （https://github.com/Kludex/starlette/blob/main/docs/middleware.md の BaseHTTPMiddleware の節）。
    def __init__(self, app: ASGIApp, *, store: SessionStateStore, is_cookie_secure: bool) -> None:
        self.app = app
        self.store = store
        self.is_cookie_secure = is_cookie_secure

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http" or not _needs_session(scope["path"]):
            await self.app(scope, receive, send)
            return
        session_id = await anyio.to_thread.run_sync(
            self._resolve_session_id, HTTPConnection(scope).cookies.get(SESSION_COOKIE_NAME)
        )
        set_cookie_header = self._build_set_cookie_header(session_id)

        async def send_with_session_cookie(message: Message) -> None:
            if message["type"] == "http.response.start":
                MutableHeaders(scope=message).append("set-cookie", set_cookie_header)
            await send(message)

        with use_session(session_id):
            await self.app(scope, receive, send_with_session_cookie)

    def _resolve_session_id(self, cookie_session_id: str | None) -> str:
        if cookie_session_id and self.store.exists(cookie_session_id):
            self.store.touch(cookie_session_id)
            return cookie_session_id
        self.store.purge_expired()
        return self.store.create_session()

    def _build_set_cookie_header(self, session_id: str) -> str:
        cookie = http.cookies.SimpleCookie()
        cookie[SESSION_COOKIE_NAME] = session_id
        morsel = cookie[SESSION_COOKIE_NAME]
        morsel["max-age"] = self.store.ttl_seconds
        morsel["path"] = "/"
        morsel["httponly"] = True
        morsel["samesite"] = "Lax"
        if self.is_cookie_secure:
            morsel["secure"] = True
        return morsel.OutputString()
