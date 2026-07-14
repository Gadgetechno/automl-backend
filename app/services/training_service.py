"""
Training Service — Orchestrates multi-model training, evaluation, persistence, and ONNX export.
Runs each model sequentially to keep memory usage predictable, updates DB progress in real-time.
"""
import asyncio
import logging
import time
import uuid
from datetime import datetime
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional

import joblib
import numpy as np
from sqlalchemy import select, update
from sqlalchemy.ext.asyncio import AsyncSession

from app.core.config import settings
from app.ml.evaluator import (
    evaluate_classification,
    evaluate_clustering,
    evaluate_regression,
    get_model_score,
    get_primary_metric,
)
from app.ml.models import ModelDefinition, get_all_models, train_model
from app.models.dataset import TrainedModel, TrainingJob

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _persist_model_pkl(estimator: Any, session_id: str, model_name: str) -> str:
    """Save a trained sklearn estimator to disk with joblib. Returns the file path string."""
    model_dir = settings.MODELS_DIR / session_id
    model_dir.mkdir(parents=True, exist_ok=True)
    pkl_path = model_dir / f"{model_name}.pkl"
    joblib.dump(estimator, pkl_path, compress=3)
    return str(pkl_path)


def _try_export_onnx(estimator: Any, model_name: str, session_id: str, n_features: int) -> Optional[str]:
    """
    Attempt ONNX export using skl2onnx.
    Returns path string on success, None on any failure.
    """
    try:
        from skl2onnx import convert_sklearn
        from skl2onnx.common.data_types import FloatTensorType

        initial_type = [("float_input", FloatTensorType([None, n_features]))]
        onnx_model = convert_sklearn(estimator, initial_types=initial_type, target_opset=17)

        onnx_dir = settings.MODELS_DIR / session_id
        onnx_dir.mkdir(parents=True, exist_ok=True)
        onnx_path = onnx_dir / f"{model_name}.onnx"

        with open(onnx_path, "wb") as f:
            f.write(onnx_model.SerializeToString())

        logger.info("ONNX export successful: %s", onnx_path)
        return str(onnx_path)
    except Exception as exc:
        logger.debug("ONNX export skipped for '%s': %s", model_name, exc)
        return None


def _extract_feature_importance(
    estimator: Any, feature_names: List[str], raw_importance: Optional[List[float]]
) -> Optional[Dict[str, float]]:
    """Build a {feature_name: importance_score} dict from raw importance array."""
    if raw_importance is None:
        return None
    if len(raw_importance) != len(feature_names):
        return None
    total = sum(abs(v) for v in raw_importance)
    if total == 0:
        return {name: 0.0 for name in feature_names}
    return {name: round(float(v) / total, 8) for name, v in zip(feature_names, raw_importance)}


def _sanitize_params(params: Dict[str, Any]) -> Dict[str, Any]:
    """Convert any non-JSON-serializable param values to strings."""
    clean: Dict[str, Any] = {}
    for k, v in params.items():
        if isinstance(v, (int, float, bool, str, type(None))):
            clean[k] = v
        else:
            clean[k] = str(v)
    return clean


async def _update_job_progress(
    db: AsyncSession,
    job_id: str,
    completed: int,
    total: int,
    current_model: str,
) -> None:
    """Persist training job progress to the database."""
    progress = round(completed / total * 100.0, 2) if total > 0 else 0.0
    await db.execute(
        update(TrainingJob)
        .where(TrainingJob.id == job_id)
        .values(
            progress=progress,
            completed_models=completed,
            current_model=current_model,
            status="running",
        )
    )
    await db.commit()


async def _mark_job_completed(db: AsyncSession, job_id: str, error: Optional[str] = None) -> None:
    """Mark a training job as completed or failed."""
    status = "failed" if error else "completed"
    await db.execute(
        update(TrainingJob)
        .where(TrainingJob.id == job_id)
        .values(
            status=status,
            progress=100.0 if not error else None,
            completed_at=datetime.utcnow(),
            error_message=error,
        )
    )
    await db.commit()


async def _save_trained_model_record(
    db: AsyncSession,
    session_id: str,
    job_id: str,
    model_def: ModelDefinition,
    task_type: str,
    metrics: Dict[str, Any],
    feature_importance: Optional[Dict[str, float]],
    params: Dict[str, Any],
    pkl_path: str,
    onnx_path: Optional[str],
    training_time: float,
    prediction_time_ms: float,
) -> TrainedModel:
    """Insert a TrainedModel record into the database and return it."""
    record = TrainedModel(
        id=str(uuid.uuid4()),
        session_id=session_id,
        job_id=job_id,
        model_name=model_def.name,
        model_class=model_def.model_class,
        task_type=task_type,
        is_tuned=False,
        is_best=False,
        model_path=pkl_path,
        onnx_path=onnx_path,
        metrics=metrics,
        feature_importance=feature_importance,
        params=params,
        training_time_seconds=round(training_time, 4),
        prediction_time_ms=round(prediction_time_ms, 4),
        created_at=datetime.utcnow(),
    )
    db.add(record)
    await db.commit()
    await db.refresh(record)
    return record


async def _mark_best_model(db: AsyncSession, session_id: str, task_type: str) -> None:
    """Find the highest-scoring model and set its is_best flag. Clears previous best."""
    result = await db.execute(
        select(TrainedModel)
        .where(
            TrainedModel.session_id == session_id,
            TrainedModel.task_type == task_type,
        )
    )
    models = result.scalars().all()

    if not models:
        return

    best: Optional[TrainedModel] = None
    best_score = float("-inf")

    for m in models:
        if m.metrics is None:
            continue
        score = get_model_score(m.metrics, task_type)
        if score > best_score:
            best_score = score
            best = m

    # Reset all is_best flags for this session/task_type
    for m in models:
        m.is_best = m.id == (best.id if best else None)

    await db.commit()


# ---------------------------------------------------------------------------
# Main training orchestrator
# ---------------------------------------------------------------------------

async def run_training(
    session_id: str,
    job_id: str,
    X_train: np.ndarray,
    X_test: np.ndarray,
    y_train: Optional[np.ndarray],
    y_test: Optional[np.ndarray],
    feature_names: List[str],
    task_type: str,
    target_column: Optional[str],
    progress_callback: Callable[[str, int, int], None],
    db_session: AsyncSession,
) -> List[Dict[str, Any]]:
    """
    Train all models for the given task_type, evaluate them, save to disk and DB.

    Parameters
    ----------
    session_id : str
        AutoML session identifier.
    job_id : str
        The TrainingJob row ID.
    X_train, X_test : np.ndarray
        Feature matrices.
    y_train, y_test : np.ndarray or None
        Target arrays (None for clustering).
    feature_names : list[str]
        Column names of features.
    task_type : str
        'classification', 'regression', or 'clustering'.
    target_column : str or None
        Name of the target column.
    progress_callback : Callable[[model_name, completed, total], None]
        Called after each model finishes.
    db_session : AsyncSession
        SQLAlchemy async session (must be externally managed).

    Returns
    -------
    list of result dicts, one per successfully trained model.
    """
    model_defs: List[ModelDefinition] = get_all_models(task_type)
    total = len(model_defs)
    completed = 0
    results: List[Dict[str, Any]] = []
    loop = asyncio.get_event_loop()

    # Mark job as running
    await db_session.execute(
        update(TrainingJob)
        .where(TrainingJob.id == job_id)
        .values(status="running", started_at=datetime.utcnow(), total_models=total)
    )
    await db_session.commit()

    for model_def in model_defs:
        model_name = model_def.name
        logger.info("Training model '%s' (%d/%d) for session %s", model_name, completed + 1, total, session_id)

        try:
            # ── CPU-bound training in thread pool ──────────────────────────
            train_result: Dict[str, Any] = await loop.run_in_executor(
                None,
                train_model,
                model_def,
                X_train,
                y_train,
                X_test,
            )

            estimator = train_result["estimator"]
            y_pred = train_result["y_pred"]
            y_prob = train_result.get("y_prob")
            training_time = train_result["training_time_seconds"]
            prediction_time_ms = train_result["prediction_time_ms"]
            raw_importance = train_result.get("feature_importance")

            # ── Evaluation ─────────────────────────────────────────────────
            if task_type == "classification":
                metrics = evaluate_classification(
                    y_true=y_test,
                    y_pred=y_pred,
                    y_prob=y_prob,
                    estimator=estimator,
                    X_train=X_train,
                    y_train=y_train,
                    cv_folds=settings.CV_FOLDS,
                )
            elif task_type == "regression":
                metrics = evaluate_regression(
                    y_true=y_test,
                    y_pred=y_pred,
                    estimator=estimator,
                    X_train=X_train,
                    y_train=y_train,
                    cv_folds=settings.CV_FOLDS,
                )
            elif task_type == "clustering":
                labels = y_pred  # cluster assignments on training data
                metrics = evaluate_clustering(X=X_train, labels=labels)
            else:
                metrics = {}

            # ── Save model pickle ──────────────────────────────────────────
            pkl_path = await loop.run_in_executor(
                None, _persist_model_pkl, estimator, session_id, model_name
            )

            # ── ONNX export (optional, non-fatal) ─────────────────────────
            n_features = X_train.shape[1] if X_train.ndim > 1 else 1
            onnx_path = await loop.run_in_executor(
                None, _try_export_onnx, estimator, model_name, session_id, n_features
            )

            # ── Feature importance dict ────────────────────────────────────
            fi_dict = _extract_feature_importance(estimator, feature_names, raw_importance)

            # ── Params ─────────────────────────────────────────────────────
            raw_params = train_result.get("params", {})
            clean_params = _sanitize_params(raw_params)

            # ── Persist to DB ──────────────────────────────────────────────
            record = await _save_trained_model_record(
                db=db_session,
                session_id=session_id,
                job_id=job_id,
                model_def=model_def,
                task_type=task_type,
                metrics=metrics,
                feature_importance=fi_dict,
                params=clean_params,
                pkl_path=pkl_path,
                onnx_path=onnx_path,
                training_time=training_time,
                prediction_time_ms=prediction_time_ms,
            )

            results.append({
                "model_id": record.id,
                "model_name": model_name,
                "metrics": metrics,
                "pkl_path": pkl_path,
                "onnx_path": onnx_path,
            })

            logger.info(
                "Model '%s' done — score=%.4f train_time=%.2fs",
                model_name,
                get_model_score(metrics, task_type),
                training_time,
            )

        except Exception as exc:
            logger.error("Model '%s' failed with error: %s", model_name, exc, exc_info=True)
            # Record a failed placeholder so the job still progresses
            failed_record = TrainedModel(
                id=str(uuid.uuid4()),
                session_id=session_id,
                job_id=job_id,
                model_name=model_name,
                model_class=model_def.model_class,
                task_type=task_type,
                is_tuned=False,
                is_best=False,
                metrics={"error": str(exc)},
                created_at=datetime.utcnow(),
            )
            db_session.add(failed_record)
            await db_session.commit()

        finally:
            completed += 1
            # Update progress in DB
            await _update_job_progress(db_session, job_id, completed, total, model_name)
            # Invoke caller callback
            try:
                progress_callback(model_name, completed, total)
            except Exception:
                pass  # Callbacks must never crash the training loop

    # ── Mark best model ────────────────────────────────────────────────────
    try:
        await _mark_best_model(db_session, session_id, task_type)
    except Exception as exc:
        logger.warning("Could not mark best model: %s", exc)

    # ── Mark job completed ─────────────────────────────────────────────────
    await _mark_job_completed(db_session, job_id, error=None)

    logger.info(
        "Training complete for session %s. %d/%d models succeeded.",
        session_id, len(results), total
    )
    return results
