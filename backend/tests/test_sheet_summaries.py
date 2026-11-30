import io
from unittest.mock import patch

import pandas as pd
from fastapi.testclient import TestClient

from app.main import app
from app.services import data_processor as state


DEFAULT_SHEET_SHAPES = [
    ("人口関係データ", 44, 10),
    ("県外転出状況", 44, 6),
    ("平均値", 7, 2),
    ("人口ピラミッド", 8800, 4),
    ("想定される原因", 44, 48),
]


def workbook():
    stream = io.BytesIO()
    with pd.ExcelWriter(stream, engine="openpyxl") as writer:
        pd.DataFrame({"市町村": ["水戸市", "日立市"], "value": [1, 2]}).to_excel(
            writer, sheet_name="first", index=False,
        )
    return stream.getvalue()


def upload(client, filename, contents):
    response = client.post("/api/upload", files={"file": (filename, contents)})
    assert response.status_code == 200, response.text


def test_default_session_lists_five_sheets_with_columns():
    with TestClient(app) as client:
        response = client.get("/api/data/sheets")
    assert response.status_code == 200
    sheets = response.json()["sheets"]
    assert [(s["name"], s["rows"], len(s["columns"])) for s in sheets] == DEFAULT_SHEET_SHAPES
    causes = sheets[-1]
    assert causes["columns"][0] == "茨城県"
    assert causes["columns"][1] == "1人当たりの課税所得(都道府県税ベース)(千円/人)"


def test_uploaded_workbook_lists_only_its_own_sheets():
    with TestClient(app) as client:
        upload(client, "test.xlsx", workbook())
        assert client.get("/api/data/sheets").json() == {
            "sheets": [{"name": "first", "rows": 2, "columns": ["市町村", "value"]}],
        }


def test_csv_upload_lists_single_entry_named_after_file():
    with TestClient(app) as client:
        upload(client, "test.csv", "市町村,人口\n水戸市,1\n日立市,2\n".encode("utf-8"))
        assert client.get("/api/data/sheets").json() == {
            "sheets": [{"name": "test.csv", "rows": 2, "columns": ["市町村", "人口"]}],
        }


def test_cleared_session_returns_empty_sheet_list():
    state.clear_analysis_state()
    assert state.read_sheet_summaries() == []


def test_reset_default_in_one_session_keeps_other_session_sheets():
    with TestClient(app) as resetting_client, TestClient(app) as custom_client:
        upload(custom_client, "other.xlsx", workbook())
        upload(resetting_client, "test.xlsx", workbook())
        assert resetting_client.post("/api/data/reset-default").status_code == 200
        resetting_sheets = resetting_client.get("/api/data/sheets").json()["sheets"]
        assert [s["name"] for s in resetting_sheets] == [name for name, _, _ in DEFAULT_SHEET_SHAPES]
        assert [s["name"] for s in custom_client.get("/api/data/sheets").json()["sheets"]] == ["first"]


def test_sheet_summaries_do_not_copy_default_frames():
    with patch.object(pd.DataFrame, "copy", side_effect=AssertionError("default frame copied")):
        summaries = state.read_sheet_summaries()
    assert len(summaries) == len(DEFAULT_SHEET_SHAPES)
