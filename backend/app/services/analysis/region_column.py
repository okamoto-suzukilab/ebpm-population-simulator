"""地域キー列（市町村名の列）の検出と正規化。

Excel の左上セル（A1）が空欄のままアップロードされることがあり、その場合
pandas は列名を ``Unnamed: 0`` として読み込む。また、シートごとに
「茨城県」「市町村」など見出しが揺れているケースもある。
ここでは列名が空欄でも既知の見出しでも同じように扱えるようにする。
"""

from __future__ import annotations

import re

import pandas as pd

# 見出しとして明示的に想定している地域列名（優先順）
REGION_COLUMN_CANDIDATES = ["市町村", "市町村名", "自治体名", "茨城県"]

# 部分一致で地域列とみなすキーワード
REGION_COLUMN_KEYWORDS = ["市町村", "自治体", "地域名", "団体名", "都道府県"]

# 見出しが空欄だった場合に補う既定の列名
DEFAULT_REGION_COLUMN = "市町村"

_UNNAMED_PATTERN = re.compile(r"^unnamed:\s*\d+(\.\d+)?$")


def is_blank_header(name: object) -> bool:
    """pandas が空欄セルに割り当てる見出し（``Unnamed: 0`` 等）かどうか。"""
    if name is None or (isinstance(name, float) and pd.isna(name)):
        return True
    text = str(name).strip()
    if not text or text.lower() == "nan":
        return True
    return bool(_UNNAMED_PATTERN.match(text.lower()))


def _looks_like_region_values(series: pd.Series) -> bool:
    """値が「水戸市」のような数値化できない文字列で占められているか。"""
    values = series.dropna()
    if values.empty:
        return False
    if pd.api.types.is_numeric_dtype(values):
        return False

    numeric = pd.to_numeric(
        values.astype(str).str.replace(",", "", regex=False).str.strip(),
        errors="coerce",
    )
    return bool(numeric.isna().mean() > 0.5)


def find_region_column(df: pd.DataFrame, required: bool = True) -> str | None:
    """地域列を検出する。

    1. 既知の見出しと完全一致する列
    2. 地域を示すキーワードを含む見出しの列
    3. 見出しが空欄で、値が地域名らしい先頭付近の列
    """
    if df is None or len(df.columns) == 0:
        if required:
            raise ValueError("地域を特定する列が見つかりませんでした。")
        return None

    columns = list(df.columns)

    for candidate in REGION_COLUMN_CANDIDATES:
        if candidate in columns:
            return candidate

    for col in columns:
        if is_blank_header(col):
            continue
        text = str(col)
        if any(keyword in text for keyword in REGION_COLUMN_KEYWORDS):
            return col

    for col in columns:
        if is_blank_header(col) and _looks_like_region_values(df[col]):
            return col

    if required:
        raise ValueError("地域を特定する列が見つかりませんでした。")
    return None


def resolve_region_column(df: pd.DataFrame, preferred: str | None = None) -> str:
    """``preferred``（PCA 結果の地域列名）を優先しつつ、無ければ自力で検出する。

    シートごとに見出しが違っていても解析を続けられるようにするための逃げ道。
    """
    if preferred is not None and preferred in df.columns:
        return preferred
    return find_region_column(df, required=True)


def align_region_column(df: pd.DataFrame, region_col: str) -> pd.DataFrame:
    """``df`` の地域列名を ``region_col`` に揃えた（必要なら改名した）コピーを返す。"""
    if not region_col:
        raise ValueError("地域を特定する列が見つかりませんでした。")
    if region_col in df.columns:
        return df

    detected = find_region_column(df, required=False)
    if detected is None:
        raise ValueError("地域を特定する列が見つかりませんでした。")
    return df.rename(columns={detected: region_col})


def _pick_canonical_name(detected: dict[str, str | None]) -> str:
    """検出済みの地域列名から、ファイル全体で使う正式名称を決める。

    見出しが入力されているシートがあればそれを尊重し（「茨城県」も可）、
    すべて空欄なら既定名を使う。
    """
    for name in detected.values():
        if name is not None and not is_blank_header(name):
            return str(name)
    return DEFAULT_REGION_COLUMN


def unify_region_columns(sheets: dict[str, pd.DataFrame]) -> dict[str, pd.DataFrame]:
    """全シートの地域列名を 1 つに揃える。

    A1 が空欄のシート、見出しがシート間で揺れているシートのどちらも、
    同じ地域列名で参照できる状態にして返す。
    """
    if not sheets:
        return sheets

    detected: dict[str, str | None] = {}
    for sheet_name, df in sheets.items():
        if not isinstance(df, pd.DataFrame):
            detected[sheet_name] = None
            continue
        detected[sheet_name] = find_region_column(df, required=False)

    canonical = _pick_canonical_name(detected)

    unified: dict[str, pd.DataFrame] = {}
    for sheet_name, df in sheets.items():
        region_col = detected.get(sheet_name)
        if region_col is None or region_col == canonical:
            unified[sheet_name] = df
            continue
        if canonical in df.columns:
            # 同名の別列があるシートは触らない（意図しない上書きを避ける）
            unified[sheet_name] = df
            continue
        unified[sheet_name] = df.rename(columns={region_col: canonical})

    return unified


def normalize_single_dataframe(df: pd.DataFrame) -> pd.DataFrame:
    """CSV など単一表向け。見出しが空欄の地域列に既定名を付ける。"""
    if not isinstance(df, pd.DataFrame):
        return df

    region_col = find_region_column(df, required=False)
    if region_col is None or not is_blank_header(region_col):
        return df
    if DEFAULT_REGION_COLUMN in df.columns:
        return df
    return df.rename(columns={region_col: DEFAULT_REGION_COLUMN})
