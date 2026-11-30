import contextvars
from typing import TypedDict

import pandas as pd
import pytest
from langgraph.graph import END, START, StateGraph

from app.services import data_processor as state
from app.services.analysis_session import (
    InMemorySessionStateStore, SessionNotFoundError, load_session_ttl_seconds,
    resolve_current_session_id, session_state_store, use_session,
)


def test_sessions_do_not_read_each_others_values():
    a, b = session_state_store.create_session(), session_state_store.create_session()
    with use_session(a):
        state.store_pca_result({"x": 1})
    with use_session(b):
        assert state.get_stored_pca_result() is None
    with use_session(a):
        assert state.get_stored_pca_result() == {"x": 1}


def populate():
    frame = pd.DataFrame({"x": [1, 2]})
    state.store_sheets({"first": frame})
    state.store_pca_result({"x": 1})
    state.store_pca_components_count(3)
    state.store_pca_labels({"PC1": "label"})
    state.store_impact_result({"x": 2})
    state.store_simulation_result({"nested": [3]})
    return frame


def assert_derived_empty():
    assert state.get_stored_pca_result() is None
    assert state.get_stored_pca_components_count() is None
    assert state.get_stored_pca_labels() == {}
    assert state.get_stored_impact_result() is None
    assert state.get_stored_simulation_result() is None


def test_loading_new_sheets_clears_only_that_sessions_derived_state():
    a, b = session_state_store.create_session(), session_state_store.create_session()
    with use_session(a):
        frame_a = populate()
    with use_session(b):
        populate()
        state.store_sheets({"replacement": pd.DataFrame()})
        assert_derived_empty()
        assert state.get_sheet_names() == ["replacement"]
    with use_session(a):
        assert state.get_stored_sheets("first") is frame_a
        assert state.get_stored_dataframe() is frame_a
        assert state.get_stored_pca_result() == {"x": 1}
        assert state.get_stored_pca_components_count() == 3
        assert state.get_stored_pca_labels() == {"PC1": "label"}
        assert state.get_stored_impact_result() == {"x": 2}
        assert state.get_stored_simulation_result() == {"nested": [3]}


def test_clear_pca_state_keeps_sheets_and_dataframe():
    frame = populate()
    state.clear_pca_state()
    assert state.get_stored_sheets("first") is frame
    assert state.get_stored_dataframe() is frame
    assert_derived_empty()


def test_clear_analysis_state_removes_sheets_and_derived_state():
    populate()
    state.clear_analysis_state()
    assert state.get_sheet_names() == []
    assert state.get_stored_dataframe() is None
    assert state.get_stored_sheets("first") is None
    assert_derived_empty()


def test_data_processor_outside_session_raises_runtime_error():
    with pytest.raises(RuntimeError, match="use_session"):
        contextvars.Context().run(state.get_sheet_names)


def test_expired_session_is_purged_after_ttl():
    now = [0.0]
    store = InMemorySessionStateStore(ttl_seconds=10, clock=lambda: now[0])
    sid = store.create_session()
    store.write(sid, "key", 1)
    now[0] = 11
    assert not store.exists(sid)
    assert store.purge_expired() == 1
    assert store.read(sid, "key") is None
    assert store.purge_expired() == 0


def test_write_to_purged_session_raises_without_resurrecting_it():
    now = [0.0]
    store = InMemorySessionStateStore(ttl_seconds=10, clock=lambda: now[0])
    sid = store.create_session()
    now[0] = 11
    store.purge_expired()
    with pytest.raises(SessionNotFoundError):
        store.write(sid, "key", 1)
    assert not store.exists(sid)
    assert store.read(sid, "key") is None
    store.delete_keys(sid, ["key"])
    assert not store.exists(sid)


def test_unregistered_session_id_cannot_be_written():
    with use_session("unregistered"):
        with pytest.raises(SessionNotFoundError):
            state.store_pca_result({})
        assert state.get_stored_pca_result() is None


def test_touch_extends_session_lifetime():
    now = [0.0]
    store = InMemorySessionStateStore(ttl_seconds=10, clock=lambda: now[0])
    sid = store.create_session()
    now[0] = 9
    store.touch(sid)
    now[0] = 18
    assert store.exists(sid)


def test_created_session_ids_are_distinct_43_character_tokens():
    a, b = session_state_store.create_session(), session_state_store.create_session()
    assert a != b
    assert len(a) == len(b) == 43


def test_langgraph_parallel_nodes_read_current_session():
    class GraphState(TypedDict, total=False):
        left: tuple[str, ...]
        right: tuple[str, ...]

    graph = StateGraph(GraphState)
    graph.add_node("left", lambda _: {"left": tuple(state.get_sheet_names())})
    graph.add_node("right", lambda _: {"right": tuple(state.get_sheet_names())})
    for name in ("left", "right"):
        graph.add_edge(START, name)
        graph.add_edge(name, END)
    a, b = session_state_store.create_session(), session_state_store.create_session()
    with use_session(b):
        state.store_sheets({"other": pd.DataFrame()})
    with use_session(a):
        state.store_sheets({"own": pd.DataFrame()})
        assert graph.compile().invoke({}) == {"left": ("own",), "right": ("own",)}


@pytest.mark.parametrize("value", ["0", "-1", "invalid", "1.5"])
def test_load_session_ttl_seconds_rejects_non_positive_value(monkeypatch, value):
    monkeypatch.setenv("SESSION_TTL_SECONDS", value)
    with pytest.raises(ValueError):
        load_session_ttl_seconds()


def test_load_session_ttl_seconds_default_and_override(monkeypatch):
    monkeypatch.delenv("SESSION_TTL_SECONDS", raising=False)
    assert load_session_ttl_seconds() == 86400
    monkeypatch.setenv("SESSION_TTL_SECONDS", " 10 ")
    assert load_session_ttl_seconds() == 10


def test_simulation_result_is_deep_copied_on_write_and_read():
    original = {"nested": [1]}
    state.store_simulation_result(original)
    original["nested"].append(2)
    returned = state.get_stored_simulation_result()
    returned["nested"].append(3)
    assert state.get_stored_simulation_result() == {"nested": [1]}


def test_empty_sheets_preserve_dataframe_and_derived_state():
    frame = populate()
    state.store_sheets({})
    assert state.get_sheet_names() == []
    assert state.get_stored_dataframe() is frame
    assert state.get_stored_pca_result() == {"x": 1}


def test_nested_session_context_restores_after_exception():
    outer = resolve_current_session_id()
    with pytest.raises(ValueError):
        with use_session("inner"):
            assert resolve_current_session_id() == "inner"
            raise ValueError()
    assert resolve_current_session_id() == outer

def test_evaluation_cases_use_distinct_sessions_and_restore_caller(monkeypatch):
    from evals.chatbot.cross_screen import run_evaluation

    seen = []

    class Fixture:
        def apply(self, stage):
            assert state.get_stored_pca_result() is None
            seen.append(resolve_current_session_id())
            state.store_pca_result({"stage": stage})

    def answer(**kwargs):
        return {"answer": state.get_stored_pca_result()["stage"], "answer_mode": "test"}

    monkeypatch.setattr(run_evaluation, "generate_chat_answer", answer)
    caller = resolve_current_session_id()
    state.store_pca_result({"caller": True})
    for stage in ("pca", "impact"):
        output = run_evaluation.collect_answer(
            {"fixture": stage, "question": "test", "ui_context": {}},
            Fixture(), api_key="dummy", model="test",
        )
        assert output["answer"] == stage
        assert output["error_type"] is None
    assert seen[0] != seen[1]
    assert caller not in seen
    assert resolve_current_session_id() == caller
    assert state.get_stored_pca_result() == {"caller": True}


def test_store_factory_without_database_uses_memory(monkeypatch):
    from app.services.analysis_session import build_session_state_store

    monkeypatch.delenv("DATABASE_URL", raising=False)
    assert isinstance(build_session_state_store(), InMemorySessionStateStore)


def test_store_factory_rejects_multiple_workers_without_database(monkeypatch):
    from app.services.analysis_session import build_session_state_store

    monkeypatch.delenv("DATABASE_URL", raising=False)
    monkeypatch.setenv("WEB_CONCURRENCY", "2")
    with pytest.raises(RuntimeError, match="WEB_CONCURRENCY"):
        build_session_state_store()


@pytest.mark.parametrize("value", ["", " 1 "])
def test_store_factory_allows_single_worker_without_database(monkeypatch, value):
    from app.services.analysis_session import build_session_state_store

    monkeypatch.delenv("DATABASE_URL", raising=False)
    monkeypatch.setenv("WEB_CONCURRENCY", value)
    assert isinstance(build_session_state_store(), InMemorySessionStateStore)


@pytest.mark.parametrize("value", ["0", "-1", "two"])
def test_load_web_concurrency_rejects_non_positive_value(monkeypatch, value):
    from app.services.analysis_session import load_web_concurrency

    monkeypatch.setenv("WEB_CONCURRENCY", value)
    with pytest.raises(ValueError):
        load_web_concurrency()


def test_store_factory_propagates_database_failure(monkeypatch):
    pytest.importorskip("psycopg_pool")
    from app.services.analysis_session import build_session_state_store
    from app.services.postgres_session_state_store import PostgresSessionStateStore

    monkeypatch.setenv("DATABASE_URL", "postgresql://unavailable")

    def fail(*args, **kwargs):
        raise ConnectionError("unavailable")

    monkeypatch.setattr(PostgresSessionStateStore, "open", fail)
    with pytest.raises(ConnectionError, match="unavailable"):
        build_session_state_store()


def test_postgres_connection_timeout_is_not_hidden():
    pool = pytest.importorskip("psycopg_pool")
    from app.services.postgres_session_state_store import PostgresSessionStateStore

    with pytest.raises(pool.PoolTimeout):
        PostgresSessionStateStore.open("postgresql://invalid@localhost:1/x", ttl_seconds=10,
                                       connect_timeout_seconds=1)
