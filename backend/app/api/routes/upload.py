from fastapi import APIRouter, UploadFile, File, HTTPException
from app.services.data_processor import get_dataframe_info, store_uploaded_file
from app.services.uploaded_file import UploadedFileParseError

router = APIRouter()

@router.post("/upload")
def upload_file(file: UploadFile = File(...)):
    if not file.filename.endswith(('.csv', '.xlsx', '.xls')):
        raise HTTPException(status_code=400, detail="CSV または Excel ファイルのみ対応しています.")
    
    contents = file.file.read()

    try:
        df = store_uploaded_file(file.filename, contents)
    except UploadedFileParseError as e:
        raise HTTPException(status_code=400, detail=f"ファイルの読み込みに失敗しました: {str(e)}")
    
    return get_dataframe_info(df)
