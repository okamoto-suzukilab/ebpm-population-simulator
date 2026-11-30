from fastapi import APIRouter, HTTPException
from pydantic import BaseModel
from typing import Literal

from app.services.analysis.simulation import build_simulation_options, run_simulation
from app.services.data_processor import (
    get_stored_sheets,
    get_stored_pca_result,
    get_stored_impact_result,
    store_simulation_result,
)
from app.services.chatbot.context import current_context_version

router = APIRouter()

class VariableChange(BaseModel):
    name: str
    mode: Literal["percent", "absolute"] = "percent"
    value: float

class PcChange(BaseModel):
    pc: str
    mode: Literal["deviation", "percent"] = "deviation"
    value: float

class SimulationRequest(BaseModel):
    region: str
    target: str
    variable_changes: list[VariableChange] = []
    pc_changes: list[PcChange] = []

@router.get("/simulation/options")
def get_simulation_options():
    # 未準備（PCA/Impact 未実行・シート無し）の判定は build_simulation_options に任せ、
    # 200 で {"available": False} を返す。フロントはこのフラグで案内パネルを出す。
    pca_result = get_stored_pca_result()
    impact_result = get_stored_impact_result()
    cause_df = get_stored_sheets("想定される原因")

    try:
        return build_simulation_options(pca_result, impact_result, cause_df)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

@router.post("/simulation/run")
def run_simulation_endpoint(request: SimulationRequest):
    pca_result = get_stored_pca_result()
    impact_result = get_stored_impact_result()
    sheets = get_stored_sheets("想定される原因")
    if pca_result is None or impact_result is None or sheets is None:
        raise HTTPException(
            status_code=400,
            detail="必要なデータが見つかりません。PCAの結果、インパクト分析の結果、および想定される原因のシートがすべて必要です。",
        )
    
    try:
        result = run_simulation(pca_result, impact_result, sheets, request)
        result["context_version"] = current_context_version()
        store_simulation_result(result)
        return result
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
