import pytest

from app.services.analysis_session import session_state_store, use_session


@pytest.fixture(autouse=True)
def isolated_analysis_session():
    # Direct service calls also need an explicit session (ADR 0001).
    with use_session(session_state_store.create_session()):
        yield


@pytest.fixture
def postgres_database_url():
    import os

    database_url = os.environ.get("TEST_DATABASE_URL", "").strip()
    if not database_url:
        pytest.skip("TEST_DATABASE_URL is not set")
    import psycopg

    with psycopg.connect(database_url, autocommit=True) as conn:
        conn.execute("DROP TABLE IF EXISTS session_state, sessions")
    return database_url


@pytest.fixture
def postgres_backed_analysis_state(postgres_database_url, monkeypatch):
    from app.services import data_processor
    from app.services.postgres_session_state_store import PostgresSessionStateStore
    from app.services.uploaded_file import parsed_upload_cache

    store = PostgresSessionStateStore.open(postgres_database_url, ttl_seconds=3600)
    monkeypatch.setattr(data_processor, "session_state_store", store)
    parsed_upload_cache.clear()
    try:
        with use_session(store.create_session()):
            yield store
    finally:
        parsed_upload_cache.clear()
        store.close()
