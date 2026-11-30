import io
import os
import sys

import pandas as pd
import pytest
from fastapi.testclient import TestClient

from app.main import app
from app.services import data_processor as state
from app.services.analysis_session import use_session


DEFAULT_SHEET_NAMES = ["人口関係データ", "県外転出状況", "平均値", "人口ピラミッド", "想定される原因"]
DEFAULT_STATUS = {
    "is_default": True,
    "filename": "読み込みデータ_最新版.xlsx",
    "sheet_names": DEFAULT_SHEET_NAMES,
    "rows": 44,
}


def workbook():
    stream = io.BytesIO()
    with pd.ExcelWriter(stream, engine="openpyxl") as writer:
        pd.DataFrame({"市町村": ["水戸市", "日立市"], "value": [1, 2]}).to_excel(
            writer, sheet_name="first", index=False,
        )
    return stream.getvalue()


def upload(client, filename="test.xlsx", contents=None):
    response = client.post("/api/upload", files={"file": (filename, workbook() if contents is None else contents)})
    assert response.status_code == 200, response.text


def test_fresh_session_loads_default_data_without_upload():
    assert len(state.get_stored_dataframe()) == 44
    assert state.get_sheet_names() == DEFAULT_SHEET_NAMES
    with TestClient(app) as client:
        assert client.get("/api/data/status").json() == DEFAULT_STATUS


def test_default_data_allows_all_downstream_routes():
    with TestClient(app) as client:
        assert client.get("/api/data/columns").status_code == 200
        assert client.get("/api/data/preview").json()["shape"][0] == 44
        assert client.get("/api/data/correlation").status_code == 200
        options = client.get("/api/overview/options")
        assert options.status_code == 200
        assert len(options.json()["regions"]) == 44
        assert "水戸市" in options.json()["regions"]


def test_custom_upload_overrides_default_dataset():
    with TestClient(app) as client:
        upload(client)
        assert client.get("/api/data/status").json() == {
            "is_default": False, "filename": "test.xlsx", "sheet_names": ["first"], "rows": 2,
        }
        assert client.get("/api/overview/options").json()["regions"] == sorted(["水戸市", "日立市"])


def test_csv_upload_does_not_mix_default_sheets_into_custom_data():
    with TestClient(app) as client:
        upload(client, "test.csv", "市町村,人口,面積\n水戸市,1,5\n日立市,2,3\n土浦市,4,4\n".encode("utf-8"))
        assert client.get("/api/data/status").json() == {
            "is_default": False, "filename": "test.csv", "sheet_names": [], "rows": 3,
        }
        assert client.get("/api/data/correlation").json()["columns"] == ["人口", "面積"]


def test_reset_to_default_restores_embedded_dataset():
    with TestClient(app) as client:
        upload(client)
        response = client.post("/api/data/reset-default")
        assert response.status_code == 200
        assert client.get("/api/data/status").json() == DEFAULT_STATUS
        assert len(client.get("/api/overview/options").json()["regions"]) == 44


def test_reset_to_default_clears_derived_state():
    state.store_uploaded_file("test.xlsx", workbook())
    state.store_pca_result({"x": 1})
    state.restore_default_data()
    assert state.get_stored_pca_result() is None
    assert state.get_sheet_names() == DEFAULT_SHEET_NAMES
    assert len(state.get_stored_dataframe()) == 44


def test_session_isolation_preserves_independent_data_modes():
    with TestClient(app) as custom_client, TestClient(app) as default_client:
        upload(custom_client)
        assert default_client.get("/api/data/status").json() == DEFAULT_STATUS
        assert custom_client.get("/api/data/status").json()["is_default"] is False


def test_default_data_edits_do_not_leak_into_other_sessions():
    dataframe = state.get_stored_dataframe()
    dataframe.iloc[0, 0] = "changed"
    sheet = state.get_stored_sheets("想定される原因")
    sheet.iloc[0, 0] = "changed"
    with use_session(state.session_state_store.create_session()):
        assert state.get_stored_dataframe().iloc[0, 0] != "changed"
        assert state.get_stored_sheets("想定される原因").iloc[0, 0] != "changed"


def test_clear_analysis_state_suppresses_default_for_evals():
    state.clear_analysis_state()
    assert state.get_stored_dataframe() is None
    assert state.get_sheet_names() == []
    assert state.read_data_status() == {"is_default": False, "filename": "", "sheet_names": [], "rows": 0}


def test_storing_sheets_after_clear_uses_those_sheets_only():
    state.clear_analysis_state()
    frame = pd.DataFrame({"x": [1]})
    state.store_sheets({"direct": frame})
    assert state.get_sheet_names() == ["direct"]
    assert state.get_stored_dataframe() is frame
    state.restore_default_data()
    assert state.get_sheet_names() == DEFAULT_SHEET_NAMES


def test_pyinstaller_path_resolution_locates_bundle_asset(monkeypatch, tmp_path):
    monkeypatch.setattr(sys, "frozen", True, raising=False)
    monkeypatch.setattr(sys, "_MEIPASS", str(tmp_path), raising=False)
    assert state.resolve_default_dataset_path() == os.path.join(str(tmp_path), "app", "data", "default_data.xlsx")


def test_missing_default_dataset_keeps_upload_first_behaviour(monkeypatch, tmp_path):
    monkeypatch.setattr(state, "resolve_default_dataset_path", lambda: str(tmp_path / "missing.xlsx"))
    state._parse_default_upload.cache_clear()
    try:
        assert state.get_stored_dataframe() is None
        assert state.get_sheet_names() == []
        assert state.read_data_status() == {"is_default": False, "filename": "", "sheet_names": [], "rows": 0}
    finally:
        state._parse_default_upload.cache_clear()


@pytest.mark.parametrize("spec", ["build.spec", "build_mac.spec"])
def test_pyinstaller_specs_bundle_default_dataset(spec):
    backend_dir = os.path.join(os.path.dirname(__file__), "..")
    with open(os.path.join(backend_dir, spec), encoding="utf-8") as file:
        assert '("app/data/default_data.xlsx", "app/data")' in file.read()
    assert os.path.isfile(os.path.join(backend_dir, "app", "data", "default_data.xlsx"))


def test_default_dataset_matches_evaluation_fixture():
    # Evaluations score answers against the fixture, so they only describe the app's first screen while both files match.
    backend_dir = os.path.join(os.path.dirname(__file__), "..")
    fixture = os.path.join(backend_dir, "evals", "chatbot", "cross_screen", "fixture", "読み込みデータ_最新版.xlsx")
    with open(state.resolve_default_dataset_path(), "rb") as default_file, open(fixture, "rb") as fixture_file:
        assert default_file.read() == fixture_file.read()
