import atexit
import contextvars
import os
import secrets
import threading
import time
from collections.abc import Callable, Iterable, Iterator
from contextlib import contextmanager
from dataclasses import dataclass, field
from typing import Any, Protocol

DEFAULT_SESSION_TTL_SECONDS = 24 * 60 * 60

_current_session_id: contextvars.ContextVar[str] = contextvars.ContextVar("analysis_session_id")


@contextmanager
def use_session(session_id: str) -> Iterator[None]:
    token = _current_session_id.set(session_id)
    try:
        yield
    finally:
        _current_session_id.reset(token)


def resolve_current_session_id() -> str:
    try:
        return _current_session_id.get()
    except LookupError:
        # 既定の共有セッションに戻さないのは、スレッドへの受け渡し漏れを
        # 黙って共有状態に書き込ませず、テストで検出するため（ADR 0001）。
        raise RuntimeError(
            "分析状態のセッションが設定されていません。リクエストの外では use_session() で囲んでください。"
        ) from None


class SessionNotFoundError(RuntimeError):
    pass


class SessionStateStore(Protocol):
    ttl_seconds: int

    def create_session(self) -> str: ...
    def exists(self, session_id: str) -> bool: ...
    def touch(self, session_id: str) -> None: ...
    def read(self, session_id: str, key: str) -> Any | None: ...
    def write(self, session_id: str, key: str, value: Any) -> None: ...
    def delete_keys(self, session_id: str, keys: Iterable[str]) -> None: ...
    def purge_expired(self) -> int: ...


@dataclass
class _SessionRecord:
    last_accessed_at: float
    values: dict[str, Any] = field(default_factory=dict)


class InMemorySessionStateStore:
    def __init__(self, *, ttl_seconds: int, clock: Callable[[], float] = time.monotonic) -> None:
        self.ttl_seconds = ttl_seconds
        self._clock = clock
        self._records: dict[str, _SessionRecord] = {}
        # 同じセッション内の書き込み順は保証しない（Issue #125 の決定）。このロックは、
        # purge_expired の走査中に別スレッドが dict を変えて壊れることだけを防ぐ。
        self._lock = threading.Lock()

    def create_session(self) -> str:
        session_id = secrets.token_urlsafe(32)
        with self._lock:
            self._records[session_id] = _SessionRecord(last_accessed_at=self._clock())
        return session_id

    def exists(self, session_id: str) -> bool:
        with self._lock:
            record = self._records.get(session_id)
            return record is not None and not self._is_expired(record)

    def touch(self, session_id: str) -> None:
        with self._lock:
            record = self._records.get(session_id)
            if record is not None:
                record.last_accessed_at = self._clock()

    def read(self, session_id: str, key: str) -> Any | None:
        with self._lock:
            record = self._records.get(session_id)
            return None if record is None else record.values.get(key)

    def write(self, session_id: str, key: str, value: Any) -> None:
        with self._lock:
            record = self._records.get(session_id)
            if record is None:
                # レコードを作り直さないのは、TTL を超えて走ったリクエストが、破棄済みの
                # セッションを復活させないため。結果を捨てて失敗させる（Issue #125 の TTL 破棄の契約）。
                raise SessionNotFoundError(f"session {session_id[:8]}... has expired or does not exist")
            record.values[key] = value

    def delete_keys(self, session_id: str, keys: Iterable[str]) -> None:
        with self._lock:
            record = self._records.get(session_id)
            if record is not None:
                for key in keys:
                    record.values.pop(key, None)

    def purge_expired(self) -> int:
        with self._lock:
            expired_ids = [sid for sid, record in self._records.items() if self._is_expired(record)]
            for session_id in expired_ids:
                del self._records[session_id]
        return len(expired_ids)

    def _is_expired(self, record: _SessionRecord) -> bool:
        return self._clock() - record.last_accessed_at > self.ttl_seconds


def load_session_ttl_seconds() -> int:
    raw_ttl = os.environ.get("SESSION_TTL_SECONDS", "").strip()
    if not raw_ttl:
        return DEFAULT_SESSION_TTL_SECONDS
    ttl_seconds = int(raw_ttl)
    if ttl_seconds <= 0:
        raise ValueError("SESSION_TTL_SECONDS must be a positive integer")
    return ttl_seconds


def load_web_concurrency() -> int:
    raw_concurrency = os.environ.get("WEB_CONCURRENCY", "").strip()
    if not raw_concurrency:
        return 1
    concurrency = int(raw_concurrency)
    if concurrency <= 0:
        raise ValueError("WEB_CONCURRENCY must be a positive integer")
    return concurrency


def build_session_state_store() -> SessionStateStore:
    ttl_seconds = load_session_ttl_seconds()
    database_url = os.environ.get("DATABASE_URL", "").strip()
    if not database_url:
        if load_web_concurrency() > 1:
            # Each uvicorn worker would keep its own in-memory sessions, so requests routed to
            # another worker would silently lose the analysis state (ADR 0002).
            raise RuntimeError(
                "WEB_CONCURRENCY>1 requires DATABASE_URL; in-memory session state is not shared between workers"
            )
        return InMemorySessionStateStore(ttl_seconds=ttl_seconds)
    # exe installations deliberately omit the PostgreSQL driver (ADR 0002).
    from app.services.postgres_session_state_store import PostgresSessionStateStore

    store = PostgresSessionStateStore.open(database_url, ttl_seconds=ttl_seconds)
    atexit.register(store.close)
    return store


session_state_store: SessionStateStore = build_session_state_store()
