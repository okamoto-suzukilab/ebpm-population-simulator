from fastapi import APIRouter, HTTPException, Query

from app.services.analysis.overview import build_overview_dataset, build_region_overview, build_population_pyramid, build_cause_features, build_migration_overview, build_feature_ranking
from app.services.analysis.overview_explanation import generate_overview_explanation
from app.services.data_processor import get_stored_dataframe, get_stored_sheets

router = APIRouter()


@router.get("/overview/options")
def get_overview_options():
    df = get_stored_dataframe()
    if df is None:
        raise HTTPException(
            status_code=404,
            detail="データが見つかりません。まずはファイルをアップロードしてください。",
        )

    try:
        return build_overview_dataset(df)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))


@router.get("/overview/region")
def get_region_overview(
    region: str = Query(..., description="選択する市町村"),
    compare_region: str | None = Query(None, description="比較対象の市町村（任意）"),
):
    df = get_stored_dataframe()
    if df is None:
        raise HTTPException(
            status_code=404,
            detail="データが見つかりません。まずはファイルをアップロードしてください。",
        )

    try:
        return build_region_overview(df, region, compare_region)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))

@router.get("/overview/pyramid/available")
def get_pyramid_available():
    sheet = get_stored_sheets("人口ピラミッド")
    return {
        "available": sheet is not None,
        "columns": sheet.columns.tolist() if sheet is not None else [],
    }

@router.get("/overview/pyramid")
def get_population_pyramid(
    region: str = Query(..., description="選択する市町村")
):
    sheets = get_stored_sheets("人口ピラミッド")
    if sheets is None:
        raise HTTPException(
            status_code=404,
            detail="人口ピラミッド用のシートが見つかりません。まずはファイルをアップロードしてください。",
        )
    
    try:
        return build_population_pyramid(sheets, region)
    except ValueError as exc:
        print(f"[pyramid error] {exc}")
        raise HTTPException(status_code=400, detail=str(exc))
    
@router.get("/overview/causes/available")
def get_causes_available():
    #目的変数シート
    target_sheet = get_stored_sheets("人口関係データ")

    #説明変数データ
    explanatory_sheet = get_stored_sheets("想定される原因")

    return{
        #両方そろったときだけtrue
        "available": target_sheet is not None and explanatory_sheet is not None,
        "target_sheet_columns": target_sheet.columns.tolist() if target_sheet is not None else [],
        "explanatory_sheet_columns": explanatory_sheet.columns.tolist() if explanatory_sheet is not None else [],
    }

@router.get("/overview/causes")
def get_cause_features(
    region: str = Query(..., description="選択する市町村"),
):
    #人口関係データ取得
    target_sheet = get_stored_sheets("人口関係データ")
    #想定される原因データ取得
    explanatory_sheet = get_stored_sheets("想定される原因")

    if target_sheet is None or explanatory_sheet is None:
        raise HTTPException(
            status_code=404,
            detail="目的変数シートまたは説明変数シートが見つかりません。まずはファイルをアップロードしてください。",
        )
        
    try:
        return build_cause_features(
            target_sheet_df=target_sheet,
            explanatory_sheet_df=explanatory_sheet,
            region=region,
        )
    except ValueError as exc:
        print(f"[cause features error] {exc}")
        raise HTTPException(status_code=400, detail=str(exc))
    
@router.get("/overview/migration/available")
def get_migration_available():
    #転入転出データ
    sheet = get_stored_sheets("県外転出状況")
    return {
        "available": sheet is not None,
        "columns": sheet.columns.tolist() if sheet is not None else [],
    }

@router.get("/overview/migration")
def get_migration_overview(
    region:str | None = Query(None, description="選択する市町村（任意）"),
):
    sheet = get_stored_sheets("県外転出状況")
    if sheet is None:
        raise HTTPException(
            status_code=404,
            detail="転入転出データのシートが見つかりません。まずはファイルをアップロードしてください。",
        )
    
    try:
        return build_migration_overview(sheet, region)
    except ValueError as exc:
        print(f"[migration overview error] {exc}")
        raise HTTPException(status_code=400, detail=str(exc))
    
@router.get("/overview/ranking")
def get_overview_ranking(
    feature: str = Query(..., description="ランキング対象の指標名"),
    region: str = Query(..., description="選択中の市町村"),
):
    if get_stored_dataframe() is None:
        raise HTTPException(
            status_code=404,
            detail="データが見つかりません。まずはファイルをアップロードしてください。",
        )

    try:
        return build_feature_ranking(feature, region)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))


@router.post("/overview/explain")
def explain_overview(payload: dict):
    api_key = payload.get("api_key")
    region = payload.get("region")
    compare_region = payload.get("compare_region")
    model = payload.get("model")

    if not api_key or not isinstance(api_key, str):
        raise HTTPException(status_code=400, detail="APIキーが提供されていません。")
    if not region or not isinstance(region, str):
        raise HTTPException(status_code=400, detail="地域が提供されていません。")
    
    df = get_stored_dataframe()
    if df is None:
        raise HTTPException(
            status_code=404,
            detail="データが見つかりません。まずはファイルをアップロードしてください。",
        )
    
    try:
        region_overview = build_region_overview(df, region, compare_region)
        causes = None
        migration = None
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))
    

    #目的変数シート
    target_sheet = get_stored_sheets("人口関係データ")
    #説明変数データ
    explanatory_sheet = get_stored_sheets("想定される原因")
    causes = None
    if target_sheet is not None and explanatory_sheet is not None:
            try:  
                causes = build_cause_features(
                    target_sheet_df=target_sheet,
                    explanatory_sheet_df=explanatory_sheet,
                    region=region,
                )
            except ValueError:
                causes = None

        #転入転出データ
    migration_sheet = get_stored_sheets("県外転出状況")
    migration = None
    if migration_sheet is not None:
        try:
                migration = build_migration_overview(migration_sheet, region)
        except ValueError:
                migration = None

    try:
            explanation = generate_overview_explanation(
                api_key=api_key,
                region_overview=region_overview,
                causes=causes,
                migration=migration,
                model=model,
            )
            return {"explanation": explanation}
    except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc))
    
        
    return {"explanation": explanation}