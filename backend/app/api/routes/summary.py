from fastapi import APIRouter, HTTPException
from pydantic import BaseModel

from app.services.analysis.analysis_variables import list_analysis_variable_columns
from app.services.analysis.overview import build_region_overview
from app.services.analysis.summary_explanation import generate_summary
from app.services.data_processor import get_stored_dataframe, get_stored_sheets

router = APIRouter()


class SummaryRequest(BaseModel):
    api_key: str
    region: str = ""
    overview_text: str = ""
    twodmap_text: str = ""
    contribution_summary: str = ""
    z_score_summary: str = ""
    contribution_explanation: str = ""
    model: str | None = None


def _build_target_overview(region: str) -> dict | None:
    # Missing target values must not block the summary; it is then written without them.
    df = get_stored_dataframe()
    if df is None or not region:
        return None
    try:
        return build_region_overview(df, region)
    except ValueError:
        return None


@router.post("/summary/explain")
def explain_summary(request: SummaryRequest):
    try:
        explanation = generate_summary(
            api_key=request.api_key,
            overview_text=request.overview_text,
            twodmap_text=request.twodmap_text,
            region=request.region,
            contribution_summary=request.contribution_summary,
            z_score_summary=request.z_score_summary,
            contribution_explanation=request.contribution_explanation,
            model=request.model or "gpt-4o-mini",
            variable_columns=list_analysis_variable_columns(get_stored_sheets("想定される原因")),
            target_overview=_build_target_overview(request.region),
        )
        return {"explanation": explanation}
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    except RuntimeError as e:
        raise HTTPException(status_code=500, detail=str(e))
