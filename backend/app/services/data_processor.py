import copy
import logging
import os
import secrets
import sys
import threading
from functools import lru_cache
from typing import Any, Optional

import pandas as pd

from app.services.analysis_session import resolve_current_session_id, session_state_store
from app.services.uploaded_file import (
    ParsedUpload, UploadedFileParseError, parse_uploaded_csv, parsed_upload_cache,
)

LOGGER = logging.getLogger(__name__)

DEFAULT_DATASET_FILENAME = "読み込みデータ_最新版.xlsx"

_DATAFRAME_KEY = "dataframe"
_SHEETS_KEY = "sheets"
_PCA_RESULT_KEY = "pca_result"
_PCA_COMPONENTS_COUNT_KEY = "pca_components_count"
_PCA_LABELS_KEY = "pca_labels"
_IMPACT_RESULT_KEY = "impact_result"
_SIMULATION_RESULT_KEY = "simulation_result"
_DERIVED_STATE_KEYS = (
    _PCA_RESULT_KEY, _PCA_COMPONENTS_COUNT_KEY, _PCA_LABELS_KEY,
    _IMPACT_RESULT_KEY, _SIMULATION_RESULT_KEY,
)
_UPLOADED_WORKBOOK_KEY = "uploaded_workbook"
_UPLOADED_CSV_KEY = "uploaded_csv"
_UPLOAD_VERSION_KEY = "upload_version"
_UPLOADED_FILENAME_KEY = "uploaded_filename"
_SUPPRESS_DEFAULT_KEY = "suppress_default"
_UPLOAD_KEYS = (
    _UPLOADED_WORKBOOK_KEY, _UPLOADED_CSV_KEY, _UPLOAD_VERSION_KEY,
    _UPLOADED_FILENAME_KEY, _SUPPRESS_DEFAULT_KEY,
)
_ANALYSIS_STATE_KEYS = (_DATAFRAME_KEY, _SHEETS_KEY, *_UPLOAD_KEYS, *_DERIVED_STATE_KEYS)

_default_upload_lock = threading.Lock()


def _read(key: str) -> Any | None:
    return session_state_store.read(resolve_current_session_id(), key)


def _write(key: str, value: Any) -> None:
    session_state_store.write(resolve_current_session_id(), key, value)


def resolve_default_dataset_path() -> str:
    if getattr(sys, "frozen", False):
        return os.path.join(sys._MEIPASS, "app", "data", "default_data.xlsx")
    return os.path.join(os.path.dirname(__file__), "..", "data", "default_data.xlsx")


@lru_cache(maxsize=1)
def _parse_default_upload() -> ParsedUpload:
    # A missing file falls back to requiring an upload instead of failing every route.
    try:
        with open(resolve_default_dataset_path(), "rb") as file:
            contents = file.read()
    except FileNotFoundError:
        return ParsedUpload(sheets=None, dataframe=None)
    return ParsedUpload.parse(contents, None)


def load_default_upload() -> ParsedUpload:
    # lru_cache alone does not merge concurrent first calls; each one parses, and pandas 3
    # then reads the openpyxl module another thread is still importing (Issue #173).
    with _default_upload_lock:
        return _parse_default_upload()


def preload_default_upload() -> None:
    try:
        load_default_upload()
    except Exception:
        # Every error is swallowed, not only parse errors: an unreadable or broken default dataset
        # must not take down the app and block uploads. Requests retry because lru_cache keeps no failures.
        LOGGER.exception("Failed to preload the default dataset")


def load_default_dataframe() -> Optional[pd.DataFrame]:
    dataframe = load_default_upload().dataframe
    # Copies keep one session's in-place edits from leaking into every other session's default.
    return None if dataframe is None else dataframe.copy()


def _load_shared_default_sheets() -> dict[str, pd.DataFrame]:
    return load_default_upload().sheets or {}


def _uses_default_data() -> bool:
    return all(
        _read(key) is None
        for key in (_UPLOAD_VERSION_KEY, _DATAFRAME_KEY, _SHEETS_KEY, _SUPPRESS_DEFAULT_KEY)
    )


def store_dataframe(df: pd.DataFrame) -> None:
    _write(_DATAFRAME_KEY, df)
    clear_pca_state()


def get_stored_dataframe() -> Optional[pd.DataFrame]:
    dataframe = _read(_DATAFRAME_KEY)
    if dataframe is not None:
        return dataframe
    parsed = _load_parsed_upload()
    if parsed is not None:
        return parsed.dataframe
    return load_default_dataframe() if _uses_default_data() else None


def store_pca_result(result: dict[str, Any]) -> None:
    _write(_PCA_RESULT_KEY, result)


def get_stored_pca_result() -> Optional[dict[str, Any]]:
    return _read(_PCA_RESULT_KEY)


def store_pca_components_count(count: int) -> None:
    _write(_PCA_COMPONENTS_COUNT_KEY, count)


def get_stored_pca_components_count() -> Optional[int]:
    return _read(_PCA_COMPONENTS_COUNT_KEY)


def store_pca_labels(labels: dict[str, str]) -> None:
    _write(_PCA_LABELS_KEY, labels)


def get_stored_pca_labels() -> Optional[dict[str, str]]:
    labels = _read(_PCA_LABELS_KEY)
    return {} if labels is None else labels


def clear_pca_state() -> None:
    session_state_store.delete_keys(resolve_current_session_id(), _DERIVED_STATE_KEYS)


def clear_analysis_state() -> None:
    # Without the flag a cleared session would read the default data, so callers
    # such as the "none" evaluation stage could no longer represent an empty session.
    session_state_store.delete_keys(resolve_current_session_id(), _ANALYSIS_STATE_KEYS)
    _write(_SUPPRESS_DEFAULT_KEY, True)


def restore_default_data() -> None:
    session_state_store.delete_keys(resolve_current_session_id(), _ANALYSIS_STATE_KEYS)


def read_data_status() -> dict[str, Any]:
    if _uses_default_data() and load_default_upload().dataframe is not None:
        sheet_names = list(_load_shared_default_sheets())
        dataframe = load_default_upload().dataframe
        is_default, filename = True, DEFAULT_DATASET_FILENAME
    else:
        sheet_names = get_sheet_names()
        dataframe = get_stored_dataframe()
        is_default, filename = False, _read(_UPLOADED_FILENAME_KEY) or ""
    return {
        "is_default": is_default,
        "filename": filename,
        "sheet_names": sheet_names,
        "rows": 0 if dataframe is None else len(dataframe),
    }


def read_sheet_summaries() -> list[dict[str, Any]]:
    sheets, _ = _read_sheets()
    if not sheets:
        dataframe = get_stored_dataframe()
        if dataframe is None:
            return []
        # A CSV upload has no workbook sheets, so its single table is listed under the file name.
        sheets = {_read(_UPLOADED_FILENAME_KEY) or "": dataframe}
    return [
        {"name": name, "rows": len(frame), "columns": [str(column) for column in frame.columns]}
        for name, frame in sheets.items()
    ]


def get_dataframe_info(df: pd.DataFrame) -> dict:
    return {
        "filename_accepted": True,
        "rows": len(df),
        "columns": df.columns.tolist(),
        "dtypes": df.dtypes.astype(str).to_dict(),
        "preview": df.head(5).to_dict(orient='records'),
    }


def store_sheets(sheets: dict[str, pd.DataFrame]) -> None:
    preserved_dataframe = None if sheets else get_stored_dataframe()
    _write(_SHEETS_KEY, sheets)
    if sheets:
        _write(_DATAFRAME_KEY, next(iter(sheets.values())))
    elif preserved_dataframe is not None:
        _write(_DATAFRAME_KEY, preserved_dataframe)
    # Delete only after successful writes so rejected DataFrames preserve uploaded state.
    session_state_store.delete_keys(resolve_current_session_id(), _UPLOAD_KEYS)
    if sheets:
        clear_pca_state()


def _read_sheets() -> tuple[dict[str, pd.DataFrame], bool]:
    parsed = _load_parsed_upload()
    if parsed is not None and parsed.sheets is not None:
        return parsed.sheets, False
    sheets = _read(_SHEETS_KEY)
    if sheets is not None:
        return sheets, False
    if parsed is None and _uses_default_data():
        return _load_shared_default_sheets(), True
    return {}, False


def store_uploaded_file(filename: str, contents: bytes) -> pd.DataFrame:
    session_id = resolve_current_session_id()
    if filename.endswith(".csv"):
        current_upload = _load_parsed_upload()
        parsed = ParsedUpload(
            sheets=None if current_upload is None else current_upload.sheets,
            dataframe=parse_uploaded_csv(contents),
        )
        session_state_store.delete_keys(session_id, (_DATAFRAME_KEY, _SUPPRESS_DEFAULT_KEY))
        _write(_UPLOADED_CSV_KEY, contents)
    else:
        parsed = ParsedUpload.parse(contents, None)
        if parsed.dataframe is None:
            raise UploadedFileParseError("Excel ファイルにシートがありません。")
        session_state_store.delete_keys(
            session_id, (_DATAFRAME_KEY, _SHEETS_KEY, _UPLOADED_CSV_KEY, _SUPPRESS_DEFAULT_KEY),
        )
        _write(_UPLOADED_WORKBOOK_KEY, contents)
    _write(_UPLOADED_FILENAME_KEY, filename)
    version = secrets.token_hex(8)
    # Publishing version first could cache old bytes under the new version on another worker.
    _write(_UPLOAD_VERSION_KEY, version)
    parsed_upload_cache.save(session_id, version, parsed)
    clear_pca_state()
    return parsed.dataframe


def _load_parsed_upload() -> ParsedUpload | None:
    version = _read(_UPLOAD_VERSION_KEY)
    if version is None:
        return None
    session_id = resolve_current_session_id()
    cached = parsed_upload_cache.find(session_id, version)
    if cached is not None:
        return cached
    parsed = ParsedUpload.parse(_read(_UPLOADED_WORKBOOK_KEY), _read(_UPLOADED_CSV_KEY))
    parsed_upload_cache.save(session_id, version, parsed)
    return parsed


def get_stored_sheets(sheet_name: str) -> Optional[pd.DataFrame]:
    sheets, is_shared_default = _read_sheets()
    sheet = sheets.get(sheet_name)
    return sheet.copy() if sheet is not None and is_shared_default else sheet


def get_sheet_names() -> list[str]:
    sheets, _ = _read_sheets()
    return list(sheets)

def store_impact_result(result: dict[str, Any]) -> None:
    _write(_IMPACT_RESULT_KEY, result)

def get_stored_impact_result() -> Optional[dict[str, Any]]:
    return _read(_IMPACT_RESULT_KEY)

def store_simulation_result(result: dict[str, Any]) -> None:
    _write(_SIMULATION_RESULT_KEY, copy.deepcopy(result))

def get_stored_simulation_result() -> Optional[dict[str, Any]]:
    return copy.deepcopy(_read(_SIMULATION_RESULT_KEY))
