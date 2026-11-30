from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, Field

from app.services.analysis.impact import build_impact_options, run_impact_from_pca, compute_pc_scatter
from app.services.analysis.impact_explanation import (
  build_variable_explanation_dataset,
  generate_variable_explanation,
  generate_contribution_explanation,
  generate_gap_explanation,
)
from app.services.data_processor import (
  get_stored_impact_result,
  get_stored_pca_result,
  get_stored_sheets,
  store_impact_result,
)

# Impact の目的変数（転入率/出生率/...）は「人口関係データ」シートから
# 人口・転入数等を割って計算する派生列。先頭シート (stored_df) ではなく
# 必ずこのシートを参照すること。
TARGET_SHEET_NAME = "人口関係データ"
PYRAMID_SHEET_NAME = "人口ピラミッド"

router = APIRouter()


class ImpactAnalyzeRequest(BaseModel):
    n_components: int = Field(ge=1)


class ExplainVariableRequest(BaseModel):
    api_key: str
    target: str
    feature: str
    model: str | None = None


class ContributionExplainRequest(BaseModel):
    api_key: str
    model: str | None = None


class GapExplainRequest(BaseModel):
    api_key: str
    region: str
    model: str | None = None

@router.get("/impact/options")
def get_impact_options():
    df = get_stored_sheets(TARGET_SHEET_NAME)
    if df is None:
        raise HTTPException(
            status_code=404,
            detail=f"「{TARGET_SHEET_NAME}」シートが見つかりません。",
        )

    pca_result = get_stored_pca_result()
    try:
        return build_impact_options(pca_result, df)
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))


@router.post("/impact/analyze")
def run_impact_analysis_endpoint(request: ImpactAnalyzeRequest):
    pca_result = get_stored_pca_result()
    if pca_result is None:
        raise HTTPException(status_code=400, detail="PCAの結果が見つかりません。")
    df = get_stored_sheets(TARGET_SHEET_NAME)
    if df is None:
        raise HTTPException(
            status_code=400,
            detail=f"「{TARGET_SHEET_NAME}」シートが見つかりません。",
        )
    
    pyramid_df = get_stored_sheets(PYRAMID_SHEET_NAME)

    try:
        result = run_impact_from_pca(
            pca_result=pca_result,
            df=df,
            pyramid_df=pyramid_df,
            n_components=request.n_components,
        )
        store_impact_result(result)
        return result

    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))


@router.get("/impact/pc-scatter")
def get_impact_pc_scatter(pc: str, target: str):
    try:
        return compute_pc_scatter(pc=pc, target=target)
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))


@router.post("/impact/explain-variable")
def explain_impact_variable(request: ExplainVariableRequest):
    impact_result = get_stored_impact_result()
    if impact_result is None:
        raise HTTPException(status_code=400, detail="重回帰分析の結果が見つかりません。先に分析を実行してください。")

    try:
        dataset = build_variable_explanation_dataset(
            impact_result, request.target, request.feature
        )
        explanation = generate_variable_explanation(request.api_key, dataset, request.model)
        return {"explanation": explanation}
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    except RuntimeError as e:
        raise HTTPException(status_code=500, detail=str(e))


@router.post("/impact/contribution-explain")
def explain_impact_contributions(request: ContributionExplainRequest):
    impact_result = get_stored_impact_result()
    if impact_result is None:
        raise HTTPException(status_code=400, detail="重回帰分析の結果が見つかりません。先に分析を実行してください。")

    try:
        return generate_contribution_explanation(request.api_key, impact_result, request.model)
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    except RuntimeError as e:
        raise HTTPException(status_code=500, detail=str(e))


@router.post("/impact/gap-explain")
def explain_impact_gap(request: GapExplainRequest):
    impact_result = get_stored_impact_result()
    if impact_result is None:
        raise HTTPException(status_code=400, detail="重回帰分析の結果が見つかりません。先に分析を実行してください。")

    try:
        explanation = generate_gap_explanation(
            request.api_key, request.region, impact_result.get("fit_data", {}), request.model
        )
        return {"explanation": explanation}
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    except RuntimeError as e:
        raise HTTPException(status_code=500, detail=str(e))
   