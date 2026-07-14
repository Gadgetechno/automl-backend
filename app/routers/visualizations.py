"""
Visualization Router — generates charts and serves them as static files.
POST /{session_id}/visualize  → trigger generation, returns chart list
GET  /{session_id}/visualize  → return list of already-generated charts
GET  /{session_id}/visualize/charts/{filename}  → serve a single chart PNG
GET  /{session_id}/visualize/charts-zip  → download all charts as ZIP
"""
import io
import json
import logging
import zipfile
from pathlib import Path

import pandas as pd
from fastapi import APIRouter, Depends, HTTPException
from fastapi.responses import FileResponse, StreamingResponse
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy import select

from app.core.config import settings
from app.core.database import get_db
from app.models.dataset import Session, TrainedModel
from app.schemas.visualization import VisualizationResponse, ChartMeta
from app.services.visualization_service import generate_all_charts

router = APIRouter()
logger = logging.getLogger(__name__)

BASE_URL = "http://localhost:8000"


def _charts_dir(session_id: str) -> Path:
    d = settings.DATA_DIR / "charts" / session_id
    d.mkdir(parents=True, exist_ok=True)
    return d


def _meta_path(session_id: str) -> Path:
    return _charts_dir(session_id) / "_meta.json"


def _load_meta(session_id: str) -> list:
    p = _meta_path(session_id)
    if p.exists():
        return json.loads(p.read_text())
    return []


def _save_meta(session_id: str, charts: list):
    _meta_path(session_id).write_text(json.dumps(charts, indent=2))


def _to_response(session_id: str, charts: list) -> VisualizationResponse:
    items = [
        ChartMeta(
            name=c["name"],
            group=c["group"],
            filename=c["filename"],
            url=f"{BASE_URL}/api/sessions/{session_id}/visualize/charts/{c['filename']}",
        )
        for c in charts
    ]
    return VisualizationResponse(session_id=session_id, charts=items, total=len(items))


@router.post("/{session_id}/visualize", response_model=VisualizationResponse)
async def generate_visualizations(session_id: str, db: AsyncSession = Depends(get_db)):
    """Trigger chart generation for this session. Re-runs every time."""
    result = await db.execute(select(Session).filter_by(id=session_id))
    session = result.scalar_one_or_none()
    if not session:
        raise HTTPException(status_code=404, detail="Session not found")

    # Load raw dataframe
    df = None
    file_path = Path(session.file_path)
    if file_path.exists():
        try:
            df = pd.read_csv(file_path, low_memory=False)
        except Exception:
            try:
                df = pd.read_excel(file_path)
            except Exception:
                pass

    if df is None:
        raise HTTPException(status_code=422, detail="Cannot read dataset file for visualization")

    # Load all trained models
    res2 = await db.execute(select(TrainedModel).filter_by(session_id=session_id))
    all_models = res2.scalars().all()
    valid_models = [m for m in all_models if m.metrics and "error" not in m.metrics]

    models_data = [
        {
            "model_name": m.model_name,
            "model_path": m.model_path,
            "metrics": m.metrics or {},
            "feature_importance": m.feature_importance or {},
            "training_time_seconds": m.training_time_seconds,
            "prediction_time_ms": m.prediction_time_ms,
        }
        for m in valid_models
    ]

    # Best model
    best_model = next((m for m in valid_models if m.is_best), valid_models[0] if valid_models else None)
    best_model_data = None
    if best_model:
        best_model_data = {
            "model_name": best_model.model_name,
            "model_path": best_model.model_path,
            "metrics": best_model.metrics or {},
            "feature_importance": best_model.feature_importance or {},
        }

    # SHAP data from best model
    shap_data = None
    if best_model and best_model.shap_values:
        shap_data = best_model.shap_values

    charts_dir = _charts_dir(session_id)

    charts = generate_all_charts(
        session_id=session_id,
        charts_dir=charts_dir,
        df=df,
        task_type=session.task_type or "regression",
        target_col=session.target_column,
        models_data=models_data,
        best_model_data=best_model_data,
        npz_path=session.cleaned_file_path,
        shap_data=shap_data,
    )

    _save_meta(session_id, charts)
    return _to_response(session_id, charts)


@router.get("/{session_id}/visualize", response_model=VisualizationResponse)
async def get_visualizations(session_id: str, db: AsyncSession = Depends(get_db)):
    """Return list of already-generated charts."""
    result = await db.execute(select(Session).filter_by(id=session_id))
    if not result.scalar_one_or_none():
        raise HTTPException(status_code=404, detail="Session not found")
    charts = _load_meta(session_id)
    return _to_response(session_id, charts)


@router.get("/{session_id}/visualize/charts/{filename}")
async def serve_chart(session_id: str, filename: str):
    """Serve a single chart PNG file."""
    path = _charts_dir(session_id) / filename
    if not path.exists() or not path.suffix == ".png":
        raise HTTPException(status_code=404, detail="Chart not found")
    return FileResponse(str(path), media_type="image/png")


@router.get("/{session_id}/visualize/charts-zip")
async def download_all_charts(session_id: str):
    """Stream all generated charts as a ZIP file."""
    charts_dir = _charts_dir(session_id)
    png_files = list(charts_dir.glob("*.png"))
    if not png_files:
        raise HTTPException(status_code=404, detail="No charts generated yet")

    buf = io.BytesIO()
    with zipfile.ZipFile(buf, mode="w", compression=zipfile.ZIP_DEFLATED) as zf:
        for f in png_files:
            zf.write(f, arcname=f.name)
    buf.seek(0)

    return StreamingResponse(
        buf,
        media_type="application/zip",
        headers={"Content-Disposition": f"attachment; filename=charts_{session_id[:8]}.zip"},
    )
