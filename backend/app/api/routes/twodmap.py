from fastapi import APIRouter, HTTPException, Query
from pydantic import BaseModel

from app.services.analysis.twodmap import (
    build_twodmap_dataset,
    build_twodmap_options,
    build_variable_ranking,
)
from app.services.analysis.twodmap_explanation import generate_twodmap_explanation
from app.services.data_processor import (
    get_stored_impact_result,
    get_stored_pca_result,
    get_stored_sheets,
)

EXPLANATORY_SHEET = "想定される原因"

router = APIRouter()


class ExplainRequest(BaseModel):
    api_key: str
    region: str
    target: str = "人口増減率"
    model: str | None = None


@router.get("/twodmap/options")
def get_twodmap_options():
    impact_result = get_stored_impact_result()
    explanatory_df = get_stored_sheets(EXPLANATORY_SHEET)
    return build_twodmap_options(impact_result, explanatory_df)


@router.get("/twodmap/data")
def get_twodmap_data(
    region: str = Query(...),
    target: str = Query("人口増減率"),
):
    impact_result = get_stored_impact_result()
    explanatory_df = get_stored_sheets(EXPLANATORY_SHEET)
    pca_result = get_stored_pca_result()
    if impact_result is None or explanatory_df is None:
        raise HTTPException(status_code=400, detail="重回帰分析の結果や説明変数シートが見つかりません。")

    try:
        dataset = build_twodmap_dataset(impact_result, explanatory_df, region, pca_result, target)
        return dataset
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))


@router.post("/twodmap/explain")
def explain_twodmap(request: ExplainRequest):
    impact_result = get_stored_impact_result()
    explanatory_df = get_stored_sheets(EXPLANATORY_SHEET)
    pca_result = get_stored_pca_result()
    if impact_result is None or explanatory_df is None:
        raise HTTPException(status_code=400, detail="重回帰分析の結果や説明変数シートが見つかりません。")

    try:
        dataset = build_twodmap_dataset(impact_result, explanatory_df, request.region, pca_result, request.target)
        explanation = generate_twodmap_explanation(
            request.api_key, dataset, request.model or "gpt-4o-mini", request.target
        )
        return {"explanation": explanation}
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    except RuntimeError as e:
        raise HTTPException(status_code=500, detail=str(e))
    
@router.get("/twodmap/ranking")
def get_twodmap_ranking(
    feature: str = Query(...),
    region: str = Query(...),
):
    explanatory_df = get_stored_sheets(EXPLANATORY_SHEET)
    if explanatory_df is None:
        raise HTTPException(status_code=400, detail="説明変数シートが見つかりません。")
    
    try:
        return build_variable_ranking(explanatory_df, feature, region)
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
