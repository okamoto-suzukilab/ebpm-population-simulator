import hashlib

import numpy as np
import pandas as pd
import pytest


@pytest.fixture
def postgres_store(postgres_database_url):
    from app.services.postgres_session_state_store import PostgresSessionStateStore

    store = PostgresSessionStateStore.open(postgres_database_url, ttl_seconds=10)
    try:
        yield store
    finally:
        store.close()


def test_session_ids_are_hashed(postgres_store, postgres_database_url):
    import psycopg

    session = postgres_store.create_session()
    postgres_store.write(session, "value", 1)
    with psycopg.connect(postgres_database_url) as conn:
        assert conn.execute("SELECT id FROM sessions").fetchall() == [(hashlib.sha256(session.encode()).hexdigest(),)]
        assert conn.execute("SELECT session_id FROM session_state").fetchone()[0] != session


@pytest.mark.parametrize("value", [float("nan"), float("inf"), pd.DataFrame(), np.int64(1), np.array([1])])
def test_unstorable_values_fail_without_writing(postgres_store, value):
    from app.services.postgres_session_state_store import UnstorableSessionValueError

    session = postgres_store.create_session()
    with pytest.raises(UnstorableSessionValueError):
        postgres_store.write(session, "value", value)
    assert postgres_store.read(session, "value") is None


def test_independent_stores_share_only_same_session(postgres_store, postgres_database_url):
    from app.services.postgres_session_state_store import PostgresSessionStateStore

    other = PostgresSessionStateStore.open(postgres_database_url, ttl_seconds=10)
    try:
        first, second = postgres_store.create_session(), other.create_session()
        postgres_store.write(first, "value", {"float": np.float64(1.25)})
        assert other.read(first, "value") == {"float": 1.25}
        assert other.read(second, "value") is None
        other.write(second, "value", "other")
        assert postgres_store.read(first, "value") == {"float": 1.25}
    finally:
        other.close()


def test_open_purges_expired_rows_and_preserves_live_rows(postgres_store, postgres_database_url):
    import psycopg
    from app.services.postgres_session_state_store import PostgresSessionStateStore

    expired = postgres_store.create_session()
    postgres_store.write(expired, "value", b"expired")
    with psycopg.connect(postgres_database_url, autocommit=True) as conn:
        conn.execute("UPDATE sessions SET last_accessed_at = now() - interval '1 day'")
    live = postgres_store.create_session()
    reopened = PostgresSessionStateStore.open(postgres_database_url, ttl_seconds=10)
    try:
        assert not reopened.exists(expired)
        assert reopened.read(expired, "value") is None
        assert reopened.exists(live)
    finally:
        reopened.close()


def test_throttled_touch_keeps_session_for_full_ttl(postgres_store, postgres_database_url):
    import psycopg

    session = postgres_store.create_session()
    with psycopg.connect(postgres_database_url, autocommit=True) as conn:
        conn.execute("UPDATE sessions SET last_accessed_at = now() - interval '4 seconds'")
        before = conn.execute("SELECT last_accessed_at FROM sessions").fetchone()[0]
    postgres_store.touch(session)
    with psycopg.connect(postgres_database_url, autocommit=True) as conn:
        assert conn.execute("SELECT last_accessed_at FROM sessions").fetchone()[0] == before
        conn.execute("UPDATE sessions SET last_accessed_at = last_accessed_at - interval '9 seconds'")
    assert postgres_store.exists(session)
    assert postgres_store.purge_expired() == 0


def test_rejected_overwrite_preserves_previous_value(postgres_store):
    from app.services.postgres_session_state_store import UnstorableSessionValueError

    session = postgres_store.create_session()
    postgres_store.write(session, "value", {"keep": 1})
    with pytest.raises(UnstorableSessionValueError):
        postgres_store.write(session, "value", {"invalid": float("nan")})
    assert postgres_store.read(session, "value") == {"keep": 1}
    postgres_store.write(session, "value", b"bytes")
    postgres_store.write(session, "value", {"json": 2})
    assert postgres_store.read(session, "value") == {"json": 2}
