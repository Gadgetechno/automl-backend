from fastapi import APIRouter, HTTPException, Depends
from fastapi.responses import FileResponse
from sqlalchemy.ext.asyncio import AsyncSession

from app.core.database import get_db
from app.services.export_service import (
    export_model_pkl,
    export_predictions_csv,
    export_evaluation_report_pdf,
    export_python_code,
    export_jupyter_notebook
)

router = APIRouter()

@router.get("/{session_id}/export/model/{model_id}")
async def download_model(session_id: str, model_id: str, db: AsyncSession = Depends(get_db)):
    try:
        path = await export_model_pkl(model_id, session_id, db)
        return FileResponse(path, media_type="application/octet-stream", filename=f"model_{model_id}.pkl")
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@router.get("/{session_id}/export/onnx/{model_id}")
async def download_onnx(session_id: str, model_id: str, db: AsyncSession = Depends(get_db)):
    raise HTTPException(status_code=501, detail="ONNX export not fully implemented yet")

@router.get("/{session_id}/export/predictions/{model_id}")
async def download_predictions(session_id: str, model_id: str, db: AsyncSession = Depends(get_db)):
    try:
        path = await export_predictions_csv(model_id, session_id, [], [], db) # Mock for now
        return FileResponse(path, media_type="text/csv", filename=f"predictions_{model_id}.csv")
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@router.get("/{session_id}/export/report")
async def download_report(session_id: str, db: AsyncSession = Depends(get_db)):
    try:
        path = await export_evaluation_report_pdf(session_id, db)
        return FileResponse(path, media_type="application/pdf", filename=f"report_{session_id}.pdf")
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@router.get("/{session_id}/export/code")
async def download_code(session_id: str, db: AsyncSession = Depends(get_db)):
    try:
        path = await export_python_code(session_id, {}, [], db)
        return FileResponse(path, media_type="text/x-python", filename=f"pipeline_{session_id}.py")
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@router.get("/{session_id}/export/notebook")
async def download_notebook(session_id: str, db: AsyncSession = Depends(get_db)):
    try:
        path = await export_jupyter_notebook(session_id, {}, [], db)
        return FileResponse(path, media_type="application/x-ipynb+json", filename=f"notebook_{session_id}.ipynb")
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))
