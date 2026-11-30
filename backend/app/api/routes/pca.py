from fastapi import APIRouter, HTTPException

from app.services.analysis.pca import run_pca, compute_pc_deviation_scores, compute_pc_breakdown
from app.services.analysis.pca_labeling import generate_pc_labels
from app.services.data_processor import (
    get_stored_sheets,
    get_stored_pca_labels,
    get_stored_pca_result,
    get_stored_pca_components_count,
    store_pca_components_count,
    store_pca_result,
    store_pca_labels,
)

router = APIRouter()

@router.post("/pca/run")
def pca_run_endpoint():
    sheets = get_stored_sheets("想定される原因")
    if sheets is None:
        raise HTTPException(
            status_code=404,
            detail="データが見つかりません。まずはファイルをアップロードしてください。",
        )
    
    try:
        result = run_pca(sheets)
        result["source_sheet"] = "想定される原因"
        store_pca_result(result)
        return result
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    
@router.get("/pca/result")
def get_pca_result():
    result = get_stored_pca_result()
    if result is None:
        raise HTTPException(status_code=404, detail="PCAの結果が見つかりません。")
    return result

@router.post("/pca/components")
def save_pca_components(payload: dict):
    count = payload.get("n_components")
    if not isinstance(count, int) or count < 1:
        raise HTTPException(status_code=400, detail="n_componentsは正の整数でなければなりません。")
    
    store_pca_components_count(count)
    return {"n_components": count}

@router.get("/pca/components")
def get_pca_components():
    return {"n_components": get_stored_pca_components_count()}

@router.post("/pca/labels")
def save_pca_labels(payload: dict):
    labels = payload.get("labels")
    if not isinstance(labels, dict):
        raise HTTPException(status_code=400, detail="labelsはオブジェクトでなければなりません。")
    
    normalized_labels = {str(key): str(value) for key, value in labels.items()}
    store_pca_labels(normalized_labels)
    return {"labels": normalized_labels}

@router.get("/pca/labels")
def get_pca_labels():
    return {"labels": get_stored_pca_labels()}

@router.get("/pca/regions")
def get_pca_regions():
    result = get_stored_pca_result()
    if result is None:
        raise HTTPException(status_code=404, detail="PCAの結果が見つかりません。")
    return {"regions": result.get("regions", [])}

@router.get("/pca/deviation")
def get_pca_deviation(region: str, n_components: int | None = None):
    result = get_stored_pca_result()
    if result is None:
        raise HTTPException(status_code=404, detail="PCAの結果が見つかりません。")
    
    n = (
        n_components
        or get_stored_pca_components_count()
        or len(result.get("explained_variance_ratio", []))
    )
    if not isinstance(n, int) or n < 1:
        raise HTTPException(status_code=400, detail="n_componentsは正の整数でなければなりません。")


    try:
        dev = compute_pc_deviation_scores(
            scores=result["scores"],
            regions=result["regions"],
            n_components=n,
        )
   
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    
    if region not in dev["regions"]:
        raise HTTPException(status_code=404, detail=f"{region}がPCAの結果に見つかりません。")
    
    idx = dev["regions"].index(region)
    return{
        "region": region,
        "n_components": n,  
        "labels": get_stored_pca_labels() or {},
        "selected":dev["deviation_scores"][idx],
        "others": [
            {"region": r, "deviation": dev["deviation_scores"][i]}
            for i, r in enumerate(dev["regions"])
            if i != idx
        ],
    }
@router.get("/pca/pc-breakdown")
def get_pca_pc_breakdown(
    region: str,
    pc_index: int = 0,
    loading_threshold: float = 0.0,
):
    try:
        return compute_pc_breakdown(
            region=region,
            pc_index=pc_index,
            loading_threshold=loading_threshold,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@router.post("/pca/labels/auto")
def auto_label_pca(payload: dict):
    api_key = payload.get("api_key")
    n_components = payload.get("n_components")
    model = payload.get("model")

    if not isinstance(api_key, str) or not api_key.strip():
        raise HTTPException(status_code=400, detail="APIキーが提供されていません。")
    if not isinstance(n_components, int) or n_components < 1:
        raise HTTPException(status_code=400, detail="n_componentsは正の整数でなければなりません。")
    
    result = get_stored_pca_result()
    if result is None:
        raise HTTPException(status_code=404, detail="先ににPCAを実行してください。")
    
    components = result.get("components") or []
    columns = result.get("columns") or []

    if n_components > len(components):
        raise HTTPException(status_code=400, detail=f"n_componentsは最大で{len(components)}です。")
    
    try:
        labels = generate_pc_labels(
            api_key=api_key,
            components=components[:n_components],
            feature_columns=columns,
            model=model,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    
    store_pca_labels(labels)
    return {"labels": labels}
