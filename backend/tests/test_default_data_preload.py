import threading
import time

import pandas as pd
import pytest
from fastapi.testclient import TestClient

from app.main import app
from app.services import data_processor as state
from app.services.uploaded_file import UploadedFileParseError

THREAD_COUNT = 8
THREAD_ARRIVAL_INTERVAL_SECONDS = 0.005
PARSE_SECONDS = 0.1


@pytest.fixture(autouse=True)
def empty_default_upload_cache():
    state._parse_default_upload.cache_clear()
    yield
    state._parse_default_upload.cache_clear()


@pytest.fixture
def counted_slow_parse(monkeypatch):
    calls = []

    def parse_slowly(workbook_contents, csv_contents):
        calls.append(workbook_contents)
        time.sleep(PARSE_SECONDS)
        return state.ParsedUpload(sheets={}, dataframe=None)

    monkeypatch.setattr(state.ParsedUpload, "parse", staticmethod(parse_slowly))
    return calls


def test_concurrent_first_calls_parse_default_data_once(counted_slow_parse):
    results = [None] * THREAD_COUNT
    errors = []

    def load_after(index):
        time.sleep(index * THREAD_ARRIVAL_INTERVAL_SECONDS)
        try:
            results[index] = state.load_default_upload()
        except Exception as error:
            errors.append(error)

    threads = [threading.Thread(target=load_after, args=(index,)) for index in range(THREAD_COUNT)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()

    assert errors == []
    assert len(counted_slow_parse) == 1
    assert all(result is results[0] for result in results)


def test_app_startup_parses_default_data_before_first_request(counted_slow_parse):
    with TestClient(app) as client:
        assert len(counted_slow_parse) == 1
        assert client.get("/api/data/status").status_code == 200
    assert len(counted_slow_parse) == 1


def test_app_starts_without_default_dataset(monkeypatch, tmp_path):
    monkeypatch.setattr(state, "resolve_default_dataset_path", lambda: str(tmp_path / "missing.xlsx"))
    with TestClient(app) as client:
        assert client.get("/api/health").status_code == 200
        assert client.get("/api/data/status").json()["is_default"] is False


@pytest.mark.parametrize(
    "parse_error",
    [UploadedFileParseError("broken workbook"), ValueError("error pandas did not wrap")],
    ids=["parse_error", "unwrapped_error"],
)
def test_app_starts_and_retries_when_default_dataset_cannot_be_parsed(monkeypatch, parse_error):
    parsed_on_retry = state.ParsedUpload(sheets={}, dataframe=pd.DataFrame({"value": [1]}))
    outcomes = [parse_error, parsed_on_retry]

    def fail_then_parse(workbook_contents, csv_contents):
        outcome = outcomes.pop(0)
        if isinstance(outcome, Exception):
            raise outcome
        return outcome

    monkeypatch.setattr(state.ParsedUpload, "parse", staticmethod(fail_then_parse))
    with TestClient(app) as client:
        assert client.get("/api/health").status_code == 200
    assert state.load_default_upload() is parsed_on_retry


def test_app_starts_when_default_dataset_cannot_be_read(monkeypatch, tmp_path):
    # Opening a directory raises IsADirectoryError, an OSError other than FileNotFoundError.
    monkeypatch.setattr(state, "resolve_default_dataset_path", lambda: str(tmp_path))
    with TestClient(app) as client:
        assert client.get("/api/health").status_code == 200
