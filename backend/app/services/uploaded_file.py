import io
import threading
from collections import OrderedDict
from dataclasses import dataclass

import pandas as pd

from app.services.analysis.region_column import normalize_single_dataframe, unify_region_columns


class UploadedFileParseError(ValueError):
    pass


def parse_uploaded_workbook(contents: bytes) -> dict[str, pd.DataFrame]:
    try:
        sheets = pd.read_excel(io.BytesIO(contents), sheet_name=None)
        return unify_region_columns(sheets)
    except Exception as error:
        raise UploadedFileParseError(str(error)) from error


def parse_uploaded_csv(contents: bytes) -> pd.DataFrame:
    try:
        df = pd.read_csv(io.BytesIO(contents), encoding='utf-8-sig')
        return normalize_single_dataframe(df)
    except Exception as error:
        raise UploadedFileParseError(str(error)) from error


@dataclass(frozen=True)
class ParsedUpload:
    sheets: dict[str, pd.DataFrame] | None
    dataframe: pd.DataFrame | None

    @classmethod
    def parse(cls, workbook_contents: bytes | None, csv_contents: bytes | None) -> "ParsedUpload":
        sheets = None if workbook_contents is None else parse_uploaded_workbook(workbook_contents)
        if csv_contents is not None:
            dataframe = parse_uploaded_csv(csv_contents)
        elif sheets:
            dataframe = next(iter(sheets.values()))
        else:
            dataframe = None
        return cls(sheets=sheets, dataframe=dataframe)


class ParsedUploadCache:
    def __init__(self, *, max_sessions: int = 8) -> None:
        if max_sessions < 1:
            raise ValueError("max_sessions must be positive")
        self._max_sessions = max_sessions
        self._entries: OrderedDict[tuple[str, str], ParsedUpload] = OrderedDict()
        self._lock = threading.Lock()

    def find(self, session_id: str, version: str) -> ParsedUpload | None:
        with self._lock:
            key = (session_id, version)
            parsed = self._entries.get(key)
            if parsed is not None:
                self._entries.move_to_end(key)
            return parsed

    def save(self, session_id: str, version: str, parsed: ParsedUpload) -> None:
        with self._lock:
            for key in list(self._entries):
                if key[0] == session_id:
                    del self._entries[key]
            self._entries[(session_id, version)] = parsed
            while len(self._entries) > self._max_sessions:
                self._entries.popitem(last=False)

    def clear(self) -> None:
        with self._lock:
            self._entries.clear()


parsed_upload_cache = ParsedUploadCache()
