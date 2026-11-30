import hashlib
import json
import secrets
from collections.abc import Iterable
from typing import Any

from psycopg import errors
from psycopg_pool import ConnectionPool

from app.services.analysis_session import SessionNotFoundError

_POOL_MAX_SIZE = 5
_TOUCH_INTERVAL_MAX_SECONDS = 60
_SCHEMA_LOCK_ID = 126001
_SCHEMA_STATEMENTS = (
    "CREATE TABLE IF NOT EXISTS sessions (id text PRIMARY KEY, "
    "created_at timestamptz NOT NULL DEFAULT now(), "
    "last_accessed_at timestamptz NOT NULL DEFAULT now())",
    "CREATE INDEX IF NOT EXISTS sessions_last_accessed_at_idx ON sessions (last_accessed_at)",
    "CREATE TABLE IF NOT EXISTS session_state ("
    "session_id text NOT NULL REFERENCES sessions (id) ON DELETE CASCADE, "
    "key text NOT NULL, json_value jsonb, binary_value bytea, "
    "PRIMARY KEY (session_id, key), "
    "CHECK ((json_value IS NULL) <> (binary_value IS NULL)))",
)


class UnstorableSessionValueError(TypeError):
    pass


def _hash_session_id(session_id: str) -> str:
    return hashlib.sha256(session_id.encode("utf-8")).hexdigest()


def _dump_strict_json(value: Any) -> str:
    try:
        return json.dumps(value, allow_nan=False, ensure_ascii=False)
    except (TypeError, ValueError) as error:
        # Replacing NaN with null would silently change context_version (ADR 0002).
        raise UnstorableSessionValueError(f"session value is not JSON-compatible: {error}") from error


class PostgresSessionStateStore:
    def __init__(self, pool: ConnectionPool, *, ttl_seconds: int) -> None:
        self.ttl_seconds = ttl_seconds
        self._pool = pool
        self._touch_interval_seconds = min(_TOUCH_INTERVAL_MAX_SECONDS, ttl_seconds / 2)
        # Without this allowance, throttled touches could expire active sessions early.
        self._expiry_seconds = ttl_seconds + self._touch_interval_seconds

    @classmethod
    def open(cls, database_url: str, *, ttl_seconds: int,
             connect_timeout_seconds: float = 10.0) -> "PostgresSessionStateStore":
        pool = ConnectionPool(database_url, min_size=1, max_size=_POOL_MAX_SIZE, open=True)
        try:
            pool.wait(timeout=connect_timeout_seconds)
            store = cls(pool, ttl_seconds=ttl_seconds)
            store._create_schema()
            store.purge_expired()
        except Exception:
            pool.close()
            raise
        return store

    def close(self) -> None:
        self._pool.close()

    def create_session(self) -> str:
        session_id = secrets.token_urlsafe(32)
        with self._pool.connection() as conn:
            conn.execute("INSERT INTO sessions (id) VALUES (%s)", (_hash_session_id(session_id),))
        return session_id

    def exists(self, session_id: str) -> bool:
        with self._pool.connection() as conn:
            return conn.execute(
                "SELECT 1 FROM sessions WHERE id = %s AND last_accessed_at >= "
                "now() - make_interval(secs => %s::double precision)",
                (_hash_session_id(session_id), self._expiry_seconds),
            ).fetchone() is not None

    def touch(self, session_id: str) -> None:
        with self._pool.connection() as conn:
            conn.execute(
                "UPDATE sessions SET last_accessed_at = now() WHERE id = %s "
                "AND last_accessed_at < now() - make_interval(secs => %s::double precision)",
                (_hash_session_id(session_id), self._touch_interval_seconds),
            )

    def read(self, session_id: str, key: str) -> Any | None:
        with self._pool.connection() as conn:
            row = conn.execute(
                "SELECT json_value, binary_value FROM session_state WHERE session_id = %s AND key = %s",
                (_hash_session_id(session_id), key),
            ).fetchone()
        return None if row is None else (row[1] if row[1] is not None else row[0])

    def write(self, session_id: str, key: str, value: Any) -> None:
        json_text, binary_value = (None, value) if isinstance(value, bytes) else (_dump_strict_json(value), None)
        try:
            with self._pool.connection() as conn:
                conn.execute(
                    "INSERT INTO session_state (session_id, key, json_value, binary_value) "
                    "VALUES (%s, %s, %s::jsonb, %s) ON CONFLICT (session_id, key) DO UPDATE "
                    "SET json_value = EXCLUDED.json_value, binary_value = EXCLUDED.binary_value",
                    (_hash_session_id(session_id), key, json_text, binary_value),
                )
        except errors.ForeignKeyViolation:
            raise SessionNotFoundError(f"session {session_id[:8]}... has expired or does not exist") from None

    def delete_keys(self, session_id: str, keys: Iterable[str]) -> None:
        with self._pool.connection() as conn:
            conn.execute("DELETE FROM session_state WHERE session_id = %s AND key = ANY(%s)",
                         (_hash_session_id(session_id), list(keys)))

    def purge_expired(self) -> int:
        with self._pool.connection() as conn:
            return conn.execute(
                "DELETE FROM sessions WHERE last_accessed_at < "
                "now() - make_interval(secs => %s::double precision)", (self._expiry_seconds,),
            ).rowcount

    def _create_schema(self) -> None:
        with self._pool.connection() as conn:
            # IF NOT EXISTS alone cannot prevent concurrent catalog inserts (ADR 0002).
            conn.execute("SELECT pg_advisory_xact_lock(%s)", (_SCHEMA_LOCK_ID,))
            for statement in _SCHEMA_STATEMENTS:
                conn.execute(statement)
