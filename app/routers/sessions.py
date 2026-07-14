from typing import List, Optional
import shutil

from fastapi import APIRouter, HTTPException, Depends
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy import select, delete

from app.core.database import get_db
from app.core.config import settings
from app.models.dataset import Session
from app.schemas.dataset import SessionDetail, SessionBase

router = APIRouter()

@router.get("/", response_model=List[SessionDetail])
async def list_sessions(db: AsyncSession = Depends(get_db)):
    result = await db.execute(select(Session).order_by(Session.created_at.desc()))
    sessions = result.scalars().all()
    return sessions

@router.get("/{session_id}", response_model=SessionDetail)
async def get_session(session_id: str, db: AsyncSession = Depends(get_db)):
    result = await db.execute(select(Session).filter_by(id=session_id))
    session = result.scalar_one_or_none()
    if not session:
        raise HTTPException(status_code=404, detail="Session not found")
    return session

@router.delete("/{session_id}")
async def delete_session(session_id: str, db: AsyncSession = Depends(get_db)):
    result = await db.execute(select(Session).filter_by(id=session_id))
    session = result.scalar_one_or_none()
    if not session:
        raise HTTPException(status_code=404, detail="Session not found")
        
    await db.delete(session)
    await db.commit()
    
    # Delete files
    upload_path = settings.UPLOAD_DIR / session_id
    if upload_path.exists():
        shutil.rmtree(upload_path)
        
    data_path = settings.DATA_DIR / session_id
    if data_path.exists():
        shutil.rmtree(data_path)
        
    models_path = settings.MODELS_DIR / session_id
    if models_path.exists():
        shutil.rmtree(models_path)
        
    exports_path = settings.EXPORTS_DIR / session_id
    if exports_path.exists():
        shutil.rmtree(exports_path)
        
    return {"message": "Session deleted"}

@router.patch("/{session_id}", response_model=SessionDetail)
async def update_session(session_id: str, updates: dict, db: AsyncSession = Depends(get_db)):
    result = await db.execute(select(Session).filter_by(id=session_id))
    session = result.scalar_one_or_none()
    if not session:
        raise HTTPException(status_code=404, detail="Session not found")
        
    if "target_column" in updates:
        session.target_column = updates["target_column"]
    if "task_type" in updates:
        session.task_type = updates["task_type"]
        
    await db.commit()
    return session
