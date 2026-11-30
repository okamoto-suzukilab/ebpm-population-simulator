from fastapi import APIRouter, HTTPException, Query
from pydantic import BaseModel
from app.services.data_processor import get_stored_dataframe
from app.services.data_processor import get_stored_sheets
from app.services.data_processor import read_data_status, read_sheet_summaries, restore_default_data
from app.services.analysis.correlation import compute_correlation
from app.services.analysis.scatter_correlation import (
    compute_scatter,
    compute_target_correlation,
    compute_target_scatter,
)

router = APIRouter()


class DataStatusResponse(BaseModel):
    is_default: bool
    filename: str
    sheet_names: list[str]
    rows: int


@router.get("/data/status", response_model=DataStatusResponse)
def fetch_data_status():
    return read_data_status()


class SheetSummary(BaseModel):
    name: str
    rows: int
    columns: list[str]


class SheetSummariesResponse(BaseModel):
    sheets: list[SheetSummary]


@router.get("/data/sheets", response_model=SheetSummariesResponse)
def fetch_sheet_summaries():
    return {"sheets": read_sheet_summaries()}


@router.post("/data/reset-default")
def reset_default_data():
    restore_default_data()
    return {"message": "デフォルトデータに戻しました"}


@router.get("/data/columns")
def get_columns():
    df = get_stored_dataframe()
    if df is None:
        raise HTTPException(status_code=404, detail="データが見つかりません。まずはファイルをアップロードしてください。")
    return {"columns": df.columns.tolist(), "dtypes": df.dtypes.astype(str).to_dict()}

@router.get("/data/preview")
def get_preview():
    df = get_stored_dataframe()
    if df is None:
        raise HTTPException(status_code=404, detail="データが見つかりません。まずはファイルをアップロードしてください。")
    return {"data": df.head(10).to_dict(orient='records'), "shape": list(df.shape)}

@router.get("/data/correlation")
def get_correlation():
    df = get_stored_sheets("想定される原因") 
    if df is None: 
        df = get_stored_dataframe()
    if df is None:
        raise HTTPException(status_code=404, detail="データが見つかりません。まずはファイルをアップロードしてください。")
    try:
        result = compute_correlation(df)
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))

    return result


@router.get("/data/target-correlation")
def get_target_correlation():
    try:
        return compute_target_correlation()
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))


@router.get("/data/scatter")
def get_scatter(
    col_x: str = Query(..., description="X軸の説明変数"),
    col_y: str = Query(..., description="Y軸の説明変数"),
):
    try:
        return compute_scatter(col_x, col_y)
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))


@router.get("/data/target-scatter")
def get_target_scatter(
    col_x: str = Query(..., description="X軸の説明変数"),
    col_y: str = Query(..., description="Y軸の目的変数（率）"),
):
    try:
        return compute_target_scatter(col_x, col_y)
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))