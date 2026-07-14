"""
FastAPI router for the data cleaning pipeline.

Endpoints:
  POST /{session_id}/clean  — run DataCleaner, persist artifacts, update DB
  GET  /{session_id}/clean  — retrieve stored CleaningReport
"""
import logging
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from fastapi import APIRouter, Depends, HTTPException, status
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy.future import select

from app.core.config import settings
from app.core.database import get_db
from app.ml.cleaner import DataCleaner
from app.models.dataset import Session
from app.schemas.dataset import CleaningConfig, CleaningReport

logger = logging.getLogger(__name__)

router = APIRouter()


# ─── Helpers ─────────────────────────────────────────────────────────────────

async def _get_session_or_404(session_id: str, db: AsyncSession) -> Session:
    """Fetch session row or raise 404."""
    result = await db.execute(select(Session).where(Session.id == session_id))
    session = result.scalar_one_or_none()
    if session is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Session '{session_id}' not found.",
        )
    return session


def _session_data_dir(session_id: str) -> Path:
    """Return (and create) the per-session data directory."""
    d = settings.DATA_DIR / session_id
    d.mkdir(parents=True, exist_ok=True)
    return d


# ─── POST /clean ──────────────────────────────────────────────────────────────

@router.post("/{session_id}/clean", response_model=CleaningReport)
async def clean_data(
    session_id: str,
    config: CleaningConfig,
    db: AsyncSession = Depends(get_db),
) -> CleaningReport:
    """
    Run the full data-cleaning pipeline on the uploaded CSV.

    Steps:
      1. Load CSV from session.file_path
      2. Run DataCleaner(config).fit_transform(df)
      3. Save cleaned arrays as numpy .npz
      4. Save fitted DataCleaner object with joblib
      5. Update session record in DB
      6. Return CleaningReport
    """
    session = await _get_session_or_404(session_id, db)

    # ── 1. Load the raw CSV ──────────────────────────────────────────────────
    file_path = Path(session.file_path)
    if not file_path.exists():
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail=f"Dataset file not found at '{file_path}'. Re-upload the file.",
        )

    try:
        df = pd.read_csv(file_path, low_memory=False)
    except Exception as exc:
        logger.exception("Failed to read CSV for session %s", session_id)
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail=f"Failed to parse CSV: {exc}",
        ) from exc

    # ── 2. Run DataCleaner ───────────────────────────────────────────────────
    cleaner = DataCleaner(config)
    try:
        X_train, X_test, y_train, y_test, feature_names = cleaner.fit_transform(df)
    except ValueError as exc:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail=str(exc),
        ) from exc
    except Exception as exc:
        logger.exception("DataCleaner failed for session %s", session_id)
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Cleaning pipeline error: {exc}",
        ) from exc

    # ── 3. Persist numpy arrays ──────────────────────────────────────────────
    data_dir = _session_data_dir(session_id)
    npz_path = data_dir / "cleaned.npz"
    np.savez_compressed(
        npz_path,
        X_train=X_train,
        X_test=X_test,
        y_train=y_train,
        y_test=y_test,
        feature_names=np.array(feature_names, dtype=object),
    )

    # ── 4. Persist DataCleaner (preprocessing pipeline + metadata) ───────────
    cleaner_path = data_dir / "cleaner.pkl"
    joblib.dump(cleaner, cleaner_path)

    # ── 5. Build CleaningReport ──────────────────────────────────────────────
    raw_report = cleaner.report
    original_shape: list = raw_report.get("original_shape", [df.shape[0], df.shape[1]])
    final_shape: list = raw_report.get("final_shape", [X_train.shape[0], X_train.shape[1]])

    report = CleaningReport(
        original_shape=tuple(original_shape),          # type: ignore[arg-type]
        final_shape=tuple(final_shape),                # type: ignore[arg-type]
        rows_removed=int(raw_report.get("rows_removed", 0)),
        duplicates_removed=int(raw_report.get("duplicates_removed", 0)),
        missing_filled={k: int(v) for k, v in raw_report.get("missing_filled", {}).items()},
        outliers_handled={k: int(v) for k, v in raw_report.get("outliers_handled", {}).items()},
        columns_encoded=raw_report.get("columns_encoded", []),
        columns_dropped=raw_report.get("columns_dropped", []),
        feature_names=feature_names,
        target_name=config.target_column,
        task_type=config.task_type,
        transformations=raw_report.get("transformations", []),
    )

    # ── 6. Update session in DB ──────────────────────────────────────────────
    session.status = "cleaned"
    session.target_column = config.target_column
    session.task_type = config.task_type
    session.cleaning_config = config.model_dump()
    session.cleaning_report = report.model_dump()
    session.cleaned_file_path = str(npz_path)
    await db.commit()
    await db.refresh(session)

    logger.info(
        "Cleaning complete for session %s: %s → %s, features=%d",
        session_id,
        original_shape,
        final_shape,
        len(feature_names),
    )
    return report


# ─── GET /clean ───────────────────────────────────────────────────────────────

@router.get("/{session_id}/clean")
async def get_cleaning_status(
    session_id: str,
    db: AsyncSession = Depends(get_db),
) -> dict:
    """
    Return the stored CleaningReport for a session.

    Raises 404 if the session doesn't exist, 409 if cleaning hasn't run yet.
    """
    session = await _get_session_or_404(session_id, db)

    if session.cleaning_report is None:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail="Cleaning has not been run for this session yet. "
                   "POST to /{session_id}/clean first.",
        )

    return {
        "session_id": session_id,
        "status": session.status,
        "target_column": session.target_column,
        "task_type": session.task_type,
        "cleaning_report": session.cleaning_report,
        "cleaning_config": session.cleaning_config,
    }
