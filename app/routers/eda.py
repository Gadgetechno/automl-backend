from typing import Optional

from fastapi import APIRouter, HTTPException, Depends
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy import select

from app.core.database import get_db
from app.models.dataset import Session
from app.services.eda_service import run_eda
from app.schemas.dataset import EDAResult

router = APIRouter()

@router.get("/{session_id}/eda", response_model=EDAResult)
async def get_eda(session_id: str, target_column: Optional[str] = None, task_type: Optional[str] = None, db: AsyncSession = Depends(get_db)):
    result = await db.execute(select(Session).filter_by(id=session_id))
    session = result.scalar_one_or_none()
    
    if not session:
        raise HTTPException(status_code=404, detail="Session not found")
        
    if target_column:
        session.target_column = target_column
    if task_type:
        session.task_type = task_type
        
    if not session.eda_summary:
        eda_summary = await run_eda(session.file_path, session_id)
        session.eda_summary = eda_summary
        session.status = "eda_done"
        await db.commit()
    
    return session.eda_summary

@router.get("/{session_id}/eda/correlation")
async def get_correlation(session_id: str, db: AsyncSession = Depends(get_db)):
    result = await db.execute(select(Session).filter_by(id=session_id))
    session = result.scalar_one_or_none()
    if not session or not session.eda_summary:
        raise HTTPException(status_code=404, detail="EDA not found")
    return session.eda_summary.get("correlation_matrix", {})

@router.get("/{session_id}/eda/distributions")
async def get_distributions(session_id: str, db: AsyncSession = Depends(get_db)):
    result = await db.execute(select(Session).filter_by(id=session_id))
    session = result.scalar_one_or_none()
    if not session or not session.eda_summary:
        raise HTTPException(status_code=404, detail="EDA not found")
    return session.eda_summary.get("distributions", {})
