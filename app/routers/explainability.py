import joblib
import numpy as np
from fastapi import APIRouter, HTTPException, Depends
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy import select

from app.core.database import get_db
from app.core.config import settings
from app.models.dataset import TrainedModel, Session
from app.schemas.training import SHAPResult
from app.ml.explainer import explain_model

router = APIRouter()

@router.post("/{session_id}/explain/{model_id}", response_model=SHAPResult)
async def create_explanation(session_id: str, model_id: str, db: AsyncSession = Depends(get_db)):
    result = await db.execute(select(TrainedModel).filter_by(id=model_id, session_id=session_id))
    model = result.scalar_one_or_none()
    if not model:
        raise HTTPException(status_code=404, detail="Model not found")
        
    result = await db.execute(select(Session).filter_by(id=session_id))
    session = result.scalar_one_or_none()
        
    if not model.model_path:
        raise HTTPException(status_code=400, detail="Model file path not set")
        
    try:
        estimator = joblib.load(model.model_path)
        
        # Load cleaned data
        data_path = settings.DATA_DIR / session_id / "cleaned.npz"
        data = np.load(data_path)
        X_train = data['X_train']
        X_test = data['X_test']
        feature_names = data['feature_names'].tolist()
        
        explanation = explain_model(
            estimator=estimator,
            model_class=model.model_class,
            X_train=X_train,
            X_test=X_test,
            feature_names=feature_names,
            task_type=model.task_type
        )
        
        model.shap_values = explanation
        await db.commit()
        
        return SHAPResult(
            model_id=model.id,
            model_name=model.model_name,
            feature_names=feature_names,
            shap_summary=explanation.get("shap_summary", {}),
            feature_importance=explanation.get("feature_importance", {}),
            top_features=explanation.get("top_features", [])
        )
        
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@router.get("/{session_id}/explain/{model_id}", response_model=SHAPResult)
async def get_explanation(session_id: str, model_id: str, db: AsyncSession = Depends(get_db)):
    result = await db.execute(select(TrainedModel).filter_by(id=model_id, session_id=session_id))
    model = result.scalar_one_or_none()
    if not model:
        raise HTTPException(status_code=404, detail="Model not found")
        
    if not model.shap_values:
        raise HTTPException(status_code=404, detail="Explanation not yet generated for this model")
        
    # We need feature names
    data_path = settings.DATA_DIR / session_id / "cleaned.npz"
    try:
        data = np.load(data_path)
        feature_names = data['feature_names'].tolist()
    except Exception:
        feature_names = []
        
    return SHAPResult(
        model_id=model.id,
        model_name=model.model_name,
        feature_names=feature_names,
        shap_summary=model.shap_values.get("shap_summary", {}),
        feature_importance=model.shap_values.get("feature_importance", {}),
        top_features=model.shap_values.get("top_features", [])
    )
