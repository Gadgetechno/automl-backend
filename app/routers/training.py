import asyncio
import json
import logging
import uuid

import numpy as np
from fastapi import APIRouter, HTTPException, Depends, BackgroundTasks
from fastapi.responses import StreamingResponse
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy import select

from app.core.database import get_db, AsyncSessionLocal
from app.models.dataset import Session, TrainingJob, TrainedModel
from app.schemas.training import TrainingRequest, TrainingJobStatus, LeaderboardResponse, ModelResult
from app.services.training_service import run_training

router = APIRouter()
logger = logging.getLogger(__name__)


def _job_to_dict(job: TrainingJob) -> dict:
    return {
        "job_id": job.id,
        "session_id": job.session_id,
        "status": job.status,
        "progress": job.progress,
        "current_model": job.current_model,
        "completed_models": job.completed_models,
        "total_models": job.total_models,
        "error_message": job.error_message,
        "started_at": job.started_at,
        "completed_at": job.completed_at,
    }


async def _run_training_task(session_id: str, job_id: str, request: TrainingRequest):
    """
    Background task: loads cleaned .npz data from disk, then calls the training service.
    Uses its own DB session since FastAPI's request-scoped session is already closed.
    """
    async with AsyncSessionLocal() as db:
        try:
            # Load session record to get npz path and task type
            result = await db.execute(select(Session).filter_by(id=session_id))
            session = result.scalar_one_or_none()
            if not session or not session.cleaned_file_path:
                raise ValueError(f"No cleaned data found for session {session_id}")

            # Load the processed arrays from disk
            npz = np.load(session.cleaned_file_path, allow_pickle=True)
            X_train = npz["X_train"]
            X_test = npz["X_test"]
            y_train = npz["y_train"] if "y_train" in npz else None
            y_test = npz["y_test"] if "y_test" in npz else None
            feature_names = list(npz["feature_names"]) if "feature_names" in npz else [f"f{i}" for i in range(X_train.shape[1])]

            task_type = request.task_type or session.task_type or "classification"
            target_column = request.target_column or session.target_column

            logger.info(
                "Starting training for session %s: task=%s, X_train=%s, features=%d",
                session_id, task_type, X_train.shape, len(feature_names)
            )

            # Progress callback (no-op since DB is updated inside run_training)
            def progress_callback(model_name: str, completed: int, total: int):
                pass

            await run_training(
                session_id=session_id,
                job_id=job_id,
                X_train=X_train,
                X_test=X_test,
                y_train=y_train,
                y_test=y_test,
                feature_names=feature_names,
                task_type=task_type,
                target_column=target_column,
                progress_callback=progress_callback,
                db_session=db,
            )

        except Exception as exc:
            logger.error("Training task failed for session %s: %s", session_id, exc, exc_info=True)
            # Mark job as failed in DB
            from sqlalchemy import update
            from app.models.dataset import TrainingJob
            await db.execute(
                update(TrainingJob)
                .where(TrainingJob.id == job_id)
                .values(status="failed", error_message=str(exc))
            )
            await db.commit()


@router.post("/{session_id}/train", response_model=TrainingJobStatus)
async def start_training(
    session_id: str,
    request: TrainingRequest,
    background_tasks: BackgroundTasks,
    db: AsyncSession = Depends(get_db),
):
    result = await db.execute(select(Session).filter_by(id=session_id))
    session = result.scalar_one_or_none()
    if not session:
        raise HTTPException(status_code=404, detail="Session not found")

    if not session.cleaned_file_path:
        raise HTTPException(status_code=400, detail="Dataset has not been cleaned yet. Run the cleaning step first.")

    # Determine model count for initial status display
    from app.ml.models import get_all_models
    task_type = request.task_type or session.task_type or "classification"
    model_defs = get_all_models(task_type)
    total_models = len(request.models_to_train) if request.models_to_train else len(model_defs)

    job_id = str(uuid.uuid4())
    job = TrainingJob(
        id=job_id,
        session_id=session_id,
        status="pending",
        progress=0.0,
        total_models=total_models,
        completed_models=0,
    )
    db.add(job)
    await db.commit()

    background_tasks.add_task(_run_training_task, session_id, job_id, request)

    return _job_to_dict(job)


@router.get("/{session_id}/train/status", response_model=TrainingJobStatus)
async def get_training_status(session_id: str, db: AsyncSession = Depends(get_db)):
    result = await db.execute(
        select(TrainingJob).filter_by(session_id=session_id).order_by(TrainingJob.created_at.desc())
    )
    job = result.scalars().first()
    if not job:
        raise HTTPException(status_code=404, detail="Training job not found")
    return _job_to_dict(job)


@router.get("/{session_id}/train/stream")
async def stream_training_progress(session_id: str):
    async def event_generator():
        while True:
            async with AsyncSessionLocal() as db:
                result = await db.execute(
                    select(TrainingJob).filter_by(session_id=session_id).order_by(TrainingJob.created_at.desc())
                )
                job = result.scalars().first()

                if job:
                    data = json.dumps({
                        "job_id": job.id,
                        "status": job.status,
                        "progress": job.progress,
                        "current_model": job.current_model,
                        "completed_models": job.completed_models,
                        "total_models": job.total_models,
                        "error_message": job.error_message,
                    })
                    yield f"data: {data}\n\n"

                    if job.status in ["completed", "failed"]:
                        break

            await asyncio.sleep(0.5)

    return StreamingResponse(event_generator(), media_type="text/event-stream")


@router.get("/{session_id}/leaderboard", response_model=LeaderboardResponse)
async def get_leaderboard(session_id: str, db: AsyncSession = Depends(get_db)):
    result = await db.execute(select(Session).filter_by(id=session_id))
    session = result.scalar_one_or_none()
    if not session:
        raise HTTPException(status_code=404, detail="Session not found")

    result = await db.execute(select(TrainedModel).filter_by(session_id=session_id))
    models = result.scalars().all()

    # Filter out error-only models
    valid_models = [m for m in models if m.metrics and "error" not in m.metrics]

    if session.task_type == "classification":
        primary_metric = "f1"
        sorted_models = sorted(valid_models, key=lambda x: x.metrics.get("f1", 0) if x.metrics else 0, reverse=True)
    elif session.task_type == "regression":
        primary_metric = "r2"
        sorted_models = sorted(valid_models, key=lambda x: x.metrics.get("r2", -999) if x.metrics else -999, reverse=True)
    else:
        primary_metric = "silhouette"
        sorted_models = sorted(valid_models, key=lambda x: x.metrics.get("silhouette", -1) if x.metrics else -1, reverse=True)

    best_model_id = sorted_models[0].id if sorted_models else None

    return LeaderboardResponse(
        session_id=session_id,
        task_type=session.task_type or "classification",
        target_column=session.target_column or "",
        models=sorted_models,
        best_model_id=best_model_id,
        primary_metric=primary_metric,
    )
