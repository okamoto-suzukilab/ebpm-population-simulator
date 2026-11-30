import copy
import io
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import pandas as pd
import pytest
from pandas.testing import assert_frame_equal

from app.services import data_processor as state
from app.services.analysis_session import SessionNotFoundError, resolve_current_session_id, use_session
from app.services.uploaded_file import UploadedFileParseError, parsed_upload_cache


CSV_ROWS = [
    {"市町村": "水戸市", "人口": 100},
    {"市町村": "日立市", "人口": 200},
    {"市町村": "土浦市", "人口": 300},
    {"市町村": "古河市", "人口": 400},
    {"市町村": "石岡市", "人口": 500},
    {"市町村": "結城市", "人口": 600},
]


def encode_csv(encoding="utf-8"):
    lines = ["市町村,人口", *(f"{row['市町村']},{row['人口']}" for row in CSV_ROWS)]
    return ("\n".join(lines) + "\n").encode(encoding)


@pytest.mark.parametrize("encoding", ["utf-8", "utf-8-sig"])
def test_csv_upload_returns_metadata_and_saved_preview(encoding):
    from fastapi.testclient import TestClient
    from app.main import app

    with TestClient(app) as client:
        response = client.post("/api/upload", files={"file": ("test.csv", encode_csv(encoding), "text/csv")})
        assert response.status_code == 200, response.text
        assert response.json() == {
            "filename_accepted": True,
            "rows": 6,
            "columns": ["市町村", "人口"],
            "dtypes": {"市町村": "object", "人口": "int64"},
            "preview": CSV_ROWS[:5],
        }
        columns = client.get("/api/data/columns")
        assert columns.status_code == 200
        assert columns.json() == {
            "columns": ["市町村", "人口"],
            "dtypes": {"市町村": "object", "人口": "int64"},
        }
        preview = client.get("/api/data/preview")
        assert preview.status_code == 200
        assert preview.json() == {"data": CSV_ROWS, "shape": [6, 2]}


@pytest.mark.parametrize(
    ("csv_text", "expected_columns", "expected_preview"),
    [
        pytest.param("市町村,人口\n", ["市町村", "人口"], [], id="header-only"),
        pytest.param("x,y\n1,2\n3,4\n", ["x", "y"], [{"x": 1, "y": 2}, {"x": 3, "y": 4}], id="no-region"),
        pytest.param(
            ",人口\n水戸市,100\n", ["市町村", "人口"], [{"市町村": "水戸市", "人口": 100}], id="blank-region-header",
        ),
    ],
)
def test_csv_upload_accepts_tables_without_analysis_requirements(csv_text, expected_columns, expected_preview):
    from fastapi.testclient import TestClient
    from app.main import app

    with TestClient(app) as client:
        response = client.post("/api/upload", files={"file": ("test.csv", csv_text.encode("utf-8"), "text/csv")})
    assert response.status_code == 200, response.text
    assert response.json()["filename_accepted"] is True
    assert response.json()["columns"] == expected_columns
    assert response.json()["rows"] == len(expected_preview)
    assert response.json()["preview"] == expected_preview


@pytest.fixture(autouse=True)
def empty_upload_cache():
    parsed_upload_cache.clear()
    yield
    parsed_upload_cache.clear()


def workbook(value=1):
    stream = io.BytesIO()
    with pd.ExcelWriter(stream, engine="openpyxl") as writer:
        pd.DataFrame({"地域": ["水戸市"], "value": [value]}).to_excel(writer, sheet_name="first", index=False)
    return stream.getvalue()


def seed_derived_state(marker="keep"):
    state.store_pca_result({"marker": marker})
    state.store_pca_components_count(2)
    state.store_pca_labels({"PC1": marker})
    state.store_impact_result({"marker": marker})
    state.store_simulation_result({"marker": marker})


def snapshot_derived_state():
    return copy.deepcopy({
        "pca": state.get_stored_pca_result(),
        "components_count": state.get_stored_pca_components_count(),
        "labels": state.get_stored_pca_labels(),
        "impact": state.get_stored_impact_result(),
        "simulation": state.get_stored_simulation_result(),
    })


EMPTY_DERIVED_STATE = {
    "pca": None, "components_count": None, "labels": {}, "impact": None, "simulation": None,
}


@pytest.mark.parametrize("has_previous_csv", [False, True], ids=["excel", "excel-then-csv"])
@pytest.mark.parametrize("invalid_contents", [
    pytest.param(b"", id="empty"),
    pytest.param(b"city,value\n\xff,1\n", id="invalid-utf8"),
    pytest.param(b'city,value\n"unterminated,1\n', id="unclosed-quote"),
])
def test_invalid_csv_upload_preserves_previous_analysis_state(invalid_contents, has_previous_csv):
    from fastapi.testclient import TestClient
    from app.main import app

    with TestClient(app) as client:
        response = client.post("/api/upload", files={"file": ("previous.xlsx", workbook(7))})
        assert response.status_code == 200, response.text
        if has_previous_csv:
            response = client.post("/api/upload", files={"file": ("previous.csv", encode_csv(), "text/csv")})
            assert response.status_code == 200, response.text
        session_id = client.cookies["ebpm_session"]
        previous_columns = client.get("/api/data/columns").json()
        previous_preview = client.get("/api/data/preview").json()
        with use_session(session_id):
            seed_derived_state()
            previous_frame = state.get_stored_dataframe().copy(deep=True)
            previous_sheet = state.get_stored_sheets("first").copy(deep=True)
            previous_derived_state = snapshot_derived_state()

        response = client.post("/api/upload", files={"file": ("broken.csv", invalid_contents, "text/csv")})
        assert response.status_code == 400
        assert response.json()["detail"].startswith("ファイルの読み込みに失敗しました: ")
        for clear_cache in (False, True):
            if clear_cache:
                parsed_upload_cache.clear()
            columns = client.get("/api/data/columns")
            assert columns.status_code == 200
            assert columns.json() == previous_columns
            preview = client.get("/api/data/preview")
            assert preview.status_code == 200
            assert preview.json() == previous_preview
            with use_session(session_id):
                assert_frame_equal(state.get_stored_dataframe(), previous_frame)
                assert state.get_sheet_names() == ["first"]
                assert_frame_equal(state.get_stored_sheets("first"), previous_sheet)
                assert snapshot_derived_state() == previous_derived_state


def test_csv_upload_preserves_workbook_and_clears_derived_state():
    previous_sheet = state.store_uploaded_file("previous.xlsx", workbook(7)).copy(deep=True)
    seed_derived_state()

    uploaded_frame = state.store_uploaded_file("test.csv", encode_csv())
    expected_frame = pd.DataFrame(CSV_ROWS)
    assert_frame_equal(uploaded_frame, expected_frame)
    for clear_cache in (False, True):
        if clear_cache:
            parsed_upload_cache.clear()
        assert_frame_equal(state.get_stored_dataframe(), expected_frame)
        assert state.get_sheet_names() == ["first"]
        assert_frame_equal(state.get_stored_sheets("first"), previous_sheet)
        assert snapshot_derived_state() == EMPTY_DERIVED_STATE


def test_csv_upload_does_not_change_another_session():
    session_a = resolve_current_session_id()
    state.store_uploaded_file("a.xlsx", workbook(7))
    seed_derived_state("session-a")
    session_b = state.session_state_store.create_session()
    with use_session(session_b):
        state.store_uploaded_file("b.xlsx", workbook(8))
        seed_derived_state("session-b")
        previous_frame = state.get_stored_dataframe().copy(deep=True)
        previous_sheet = state.get_stored_sheets("first").copy(deep=True)
        previous_derived_state = snapshot_derived_state()

    with use_session(session_a):
        state.store_uploaded_file("test.csv", encode_csv())
        assert_frame_equal(state.get_stored_dataframe(), pd.DataFrame(CSV_ROWS))
        assert snapshot_derived_state() == EMPTY_DERIVED_STATE
    with use_session(session_b):
        assert_frame_equal(state.get_stored_dataframe(), previous_frame)
        assert state.get_sheet_names() == ["first"]
        assert_frame_equal(state.get_stored_sheets("first"), previous_sheet)
        assert snapshot_derived_state() == previous_derived_state


@pytest.mark.parametrize("encoding", ["utf-8", "utf-8-sig"])
def test_csv_upload_restores_dataframe_after_cache_clear(encoding):
    state.store_uploaded_file("test.csv", encode_csv(encoding))
    parsed_upload_cache.clear()
    assert_frame_equal(state.get_stored_dataframe(), pd.DataFrame(CSV_ROWS))
    assert state.get_sheet_names() == []


@pytest.mark.parametrize("encoding", ["utf-8", "utf-8-sig"])
def test_csv_upload_restores_dataframe_from_postgres(postgres_backed_analysis_state, encoding):
    state.store_uploaded_file("test.csv", encode_csv(encoding))
    parsed_upload_cache.clear()
    assert_frame_equal(state.get_stored_dataframe(), pd.DataFrame(CSV_ROWS))
    assert state.get_sheet_names() == []


def test_upload_restores_frames_clears_derived_state_and_parses_once():
    from app.services.uploaded_file import parse_uploaded_workbook

    state.store_pca_result({"old": 1})
    with patch("app.services.uploaded_file.parse_uploaded_workbook", wraps=parse_uploaded_workbook) as parse:
        frame = state.store_uploaded_file("test.xlsx", workbook())
        assert state.get_sheet_names() == ["first"]
        assert_frame_equal(state.get_stored_dataframe(), frame)
        assert state.get_stored_pca_result() is None
        assert parse.call_count == 1
        parsed_upload_cache.clear()
        assert_frame_equal(state.get_stored_dataframe(), frame)
        assert_frame_equal(state.get_stored_sheets("first"), frame)
        assert parse.call_count == 2


def test_invalid_upload_preserves_previous_state():
    frame = state.store_uploaded_file("test.xlsx", workbook())
    state.store_pca_result({"keep": 1})
    with pytest.raises(UploadedFileParseError):
        state.store_uploaded_file("broken.xlsx", b"not an excel")
    assert_frame_equal(state.get_stored_dataframe(), frame)
    assert state.get_stored_pca_result() == {"keep": 1}


def test_invalid_upload_http_returns_existing_error_message():
    from fastapi.testclient import TestClient
    from app.main import app

    with TestClient(app) as client:
        response = client.post("/api/upload", files={"file": ("broken.xlsx", b"not an excel")})
    assert response.status_code == 400
    assert response.json()["detail"].startswith("ファイルの読み込みに失敗しました: ")


def test_direct_sheets_and_uploaded_workbook_replace_each_other():
    state.store_uploaded_file("test.xlsx", workbook())
    frame = pd.DataFrame({"x": [2]})
    state.store_sheets({"direct": frame})
    assert state.get_sheet_names() == ["direct"]
    assert state.get_stored_sheets("direct") is frame
    uploaded = state.store_uploaded_file("test.xlsx", workbook(3))
    assert state.get_sheet_names() == ["first"]
    assert_frame_equal(state.get_stored_dataframe(), uploaded)
    state.clear_analysis_state()
    assert state.get_sheet_names() == []
    assert state.get_stored_dataframe() is None
    parsed_upload_cache.clear()
    assert state.get_stored_dataframe() is None


def test_empty_direct_sheets_preserve_uploaded_dataframe_and_derived_state():
    frame = state.store_uploaded_file("test.xlsx", workbook())
    state.store_pca_result({"keep": 1})
    state.store_sheets({})
    assert state.get_sheet_names() == []
    assert_frame_equal(state.get_stored_dataframe(), frame)
    assert state.get_stored_pca_result() == {"keep": 1}


def test_evicted_session_restores_from_bytes():
    first = resolve_current_session_id()
    frame = state.store_uploaded_file("test.xlsx", workbook())
    from app.services.uploaded_file import parse_uploaded_workbook

    for index in range(8):
        with use_session(state.session_state_store.create_session()):
            state.store_uploaded_file("test.xlsx", workbook(index))
    with use_session(first), patch("app.services.uploaded_file.parse_uploaded_workbook", wraps=parse_uploaded_workbook) as parse:
        assert_frame_equal(state.get_stored_dataframe(), frame)
        assert parse.call_count == 1


def test_postgres_rejects_direct_frames_without_losing_upload(postgres_backed_analysis_state):
    from app.services.postgres_session_state_store import UnstorableSessionValueError

    frame = state.store_uploaded_file("test.xlsx", workbook())
    with pytest.raises(UnstorableSessionValueError):
        state.store_sheets({"direct": pd.DataFrame({"x": [1]})})
    assert state.get_sheet_names() == ["first"]
    assert_frame_equal(state.get_stored_dataframe(), frame)


def test_other_worker_upload_invalidates_local_cached_version(postgres_backed_analysis_state, postgres_database_url, monkeypatch):
    from app.services.postgres_session_state_store import PostgresSessionStateStore
    from app.services.uploaded_file import ParsedUploadCache

    frame = state.store_uploaded_file("test.xlsx", workbook(1))
    other = PostgresSessionStateStore.open(postgres_database_url, ttl_seconds=3600)
    try:
        with monkeypatch.context() as worker:
            worker.setattr(state, "session_state_store", other)
            worker.setattr(state, "parsed_upload_cache", ParsedUploadCache())
            assert_frame_equal(state.get_stored_dataframe(), frame)
            updated = state.store_uploaded_file("test.xlsx", workbook(2))
        assert_frame_equal(state.get_stored_dataframe(), updated)
    finally:
        other.close()


def test_real_analysis_roundtrip_preserves_context_version(postgres_backed_analysis_state, postgres_database_url, monkeypatch):
    from app.services.analysis.pca import run_pca
    from app.services.analysis.impact import run_impact_from_pca
    from app.services.analysis.simulation import run_simulation
    from app.services.chatbot.context import current_context_version, assemble_analysis_context
    from app.services.postgres_session_state_store import PostgresSessionStateStore

    fixture = Path(__file__).resolve().parents[1] / "evals/chatbot/cross_screen/fixture/読み込みデータ_最新版.xlsx"
    state.store_uploaded_file(fixture.name, fixture.read_bytes())
    pca = run_pca(state.get_stored_sheets("想定される原因"))
    pca["source_sheet"] = "想定される原因"
    state.store_pca_result(pca)
    state.store_pca_components_count(3)
    impact = run_impact_from_pca(pca, state.get_stored_sheets("人口関係データ"), 3,
                                 state.get_stored_sheets("人口ピラミッド"))
    state.store_impact_result(impact)
    request = SimpleNamespace(region="水戸市", target="転入率", variable_changes=[],
                              pc_changes=[SimpleNamespace(pc="PC1", mode="deviation", value=10.0)])
    simulation = run_simulation(pca, impact, state.get_stored_sheets("想定される原因"), request)
    simulation["context_version"] = current_context_version()
    state.store_simulation_result(simulation)
    version = current_context_version()
    names = state.get_sheet_names()
    sheets = {name: state.get_stored_sheets(name).copy() for name in names}
    frame = state.get_stored_dataframe().copy()
    other = PostgresSessionStateStore.open(postgres_database_url, ttl_seconds=3600)
    try:
        monkeypatch.setattr(state, "session_state_store", other)
        parsed_upload_cache.clear()
        assert state.get_sheet_names() == names
        for name in names:
            assert_frame_equal(state.get_stored_sheets(name), sheets[name])
        assert_frame_equal(state.get_stored_dataframe(), frame)
        assert state.get_stored_pca_result() == pca
        assert state.get_stored_pca_components_count() == 3
        assert state.get_stored_impact_result() == impact
        assert state.get_stored_simulation_result() == simulation
        assert current_context_version() == version
        assemble_analysis_context("simulation", "水戸市", simulation_result=state.get_stored_simulation_result())
    finally:
        other.close()


def test_cache_keeps_recently_read_session_and_replaces_old_version():
    from app.services.uploaded_file import ParsedUpload, ParsedUploadCache

    cache = ParsedUploadCache(max_sessions=2)
    first = ParsedUpload(None, pd.DataFrame({"value": [1]}))
    updated = ParsedUpload(None, pd.DataFrame({"value": [2]}))
    cache.save("first", "v1", first)
    cache.save("second", "v1", first)
    assert cache.find("first", "v1") is first
    cache.save("third", "v1", first)
    assert cache.find("second", "v1") is None
    cache.save("first", "v2", updated)
    assert cache.find("first", "v1") is None
    assert cache.find("first", "v2") is updated
    cache.clear()
    assert cache.find("first", "v2") is None


def test_cache_rejects_nonpositive_capacity():
    from app.services.uploaded_file import ParsedUploadCache

    for capacity in (0, -1):
        with pytest.raises(ValueError, match="max_sessions"):
            ParsedUploadCache(max_sessions=capacity)


@pytest.mark.parametrize("error_class", [ConnectionError, SessionNotFoundError, TypeError])
def test_upload_storage_failure_returns_500_without_internal_details(monkeypatch, error_class):
    from fastapi.testclient import TestClient
    from app.main import app
    from app.api.routes import upload

    def fail_storage(filename, contents):
        raise error_class("internal database connection details")

    monkeypatch.setattr(upload, "store_uploaded_file", fail_storage)
    with TestClient(app, raise_server_exceptions=False) as client:
        response = client.post("/api/upload", files={"file": ("test.xlsx", workbook())})
    assert response.status_code == 500
    assert "internal database connection details" not in response.text
