"""Pydantic schemas for training, models, and explainability."""
from datetime import datetime
from typing import Any, Dict, List, Optional
from pydantic import BaseModel


# ─── Training ─────────────────────────────────────────────────────────────────
class TrainingRequest(BaseModel):
    target_column: str
    task_type: str  # classification | regression | clustering
    models_to_train: Optional[List[str]] = None  # None = auto-select all
    run_tuning: bool = False
    tuning_trials: int = 30


class TrainingJobStatus(BaseModel):
    job_id: str
    session_id: str
    status: str  # pending | running | completed | failed
    progress: float
    current_model: Optional[str] = None
    completed_models: int
    total_models: int
    error_message: Optional[str] = None
    started_at: Optional[datetime] = None
    completed_at: Optional[datetime] = None

    class Config:
        from_attributes = True


# ─── Model Results ────────────────────────────────────────────────────────────
class ModelMetrics(BaseModel):
    # Classification
    accuracy: Optional[float] = None
    precision: Optional[float] = None
    recall: Optional[float] = None
    f1: Optional[float] = None
    roc_auc: Optional[float] = None
    log_loss: Optional[float] = None
    # Regression
    mae: Optional[float] = None
    mse: Optional[float] = None
    rmse: Optional[float] = None
    r2: Optional[float] = None
    mape: Optional[float] = None
    # Clustering
    silhouette: Optional[float] = None
    # Common
    cv_mean: Optional[float] = None
    cv_std: Optional[float] = None


class ModelResult(BaseModel):
    id: str
    session_id: str
    model_name: str
    model_class: str
    task_type: str
    is_tuned: bool
    is_best: bool
    metrics: Optional[ModelMetrics] = None
    params: Optional[Dict[str, Any]] = None
    training_time_seconds: Optional[float] = None
    prediction_time_ms: Optional[float] = None
    created_at: datetime

    class Config:
        from_attributes = True


class LeaderboardResponse(BaseModel):
    session_id: str
    task_type: str
    target_column: str
    models: List[ModelResult]
    best_model_id: Optional[str] = None
    primary_metric: str


# ─── Tuning ───────────────────────────────────────────────────────────────────
class TuningRequest(BaseModel):
    n_trials: int = 30
    timeout_seconds: int = 300


class TuningResult(BaseModel):
    model_id: str
    model_name: str
    best_params: Dict[str, Any]
    best_score: float
    n_trials_completed: int
    improvement_pct: float
    updated_metrics: ModelMetrics


# ─── Explainability ───────────────────────────────────────────────────────────
class SHAPResult(BaseModel):
    model_id: str
    model_name: str
    feature_names: List[str]
    shap_summary: Dict[str, Any]  # feature -> {mean_abs_shap, values}
    feature_importance: Dict[str, float]
    top_features: List[str]
    interaction_values: Optional[Dict[str, Any]] = None


class PredictionExplanation(BaseModel):
    prediction: Any
    probability: Optional[float] = None
    top_positive_features: List[Dict[str, Any]]
    top_negative_features: List[Dict[str, Any]]
    base_value: float


# ─── Export ───────────────────────────────────────────────────────────────────
class ExportOptions(BaseModel):
    include_model: bool = True
    include_onnx: bool = True
    include_predictions: bool = True
    include_report: bool = True
    include_notebook: bool = True
    include_code: bool = True
