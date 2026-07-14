import os
import shutil
import uuid
from pathlib import Path

import pandas as pd
from fastapi import APIRouter, File, UploadFile, HTTPException, Depends
from sqlalchemy.ext.asyncio import AsyncSession

from app.core.config import settings
from app.core.database import get_db
from app.models.dataset import Session
from app.schemas.dataset import UploadResponse
from app.ml.detector import detect_task_and_target

router = APIRouter()

@router.post("/", response_model=UploadResponse)
async def upload_file(file: UploadFile = File(...), db: AsyncSession = Depends(get_db)):
    if not file.filename:
        raise HTTPException(status_code=400, detail="No file provided")
    
    ext = Path(file.filename).suffix.lower()
    if ext not in settings.ALLOWED_EXTENSIONS:
        raise HTTPException(status_code=400, detail=f"File extension {ext} not allowed")

    session_id = str(uuid.uuid4())
    upload_path = settings.UPLOAD_DIR / session_id
    upload_path.mkdir(parents=True, exist_ok=True)
    
    file_path = upload_path / file.filename
    
    with open(file_path, "wb") as buffer:
        shutil.copyfileobj(file.file, buffer)
        
    file_size = os.path.getsize(file_path)
    if file_size > settings.MAX_FILE_SIZE_MB * 1024 * 1024:
        raise HTTPException(status_code=400, detail=f"File too large (max {settings.MAX_FILE_SIZE_MB}MB)")

    # Read basic info
    try:
        if ext == ".csv":
            df = pd.read_csv(file_path, nrows=5000)
            with open(file_path, "r", encoding="utf-8", errors="ignore") as f:
                row_count = sum(1 for _ in f) - 1 # exclude header
        else:
            df = pd.read_excel(file_path, nrows=5000)
            row_count = pd.read_excel(file_path).shape[0]
            
        col_count = len(df.columns)
        task_type, target_col = detect_task_and_target(df)
        
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"Failed to read file: {e}")

    session_db = Session(
        id=session_id,
        filename=file.filename,
        file_path=str(file_path),
        file_size_bytes=file_size,
        row_count=row_count,
        col_count=col_count,
        task_type=task_type,
        target_column=target_col,
        status="uploaded"
    )
    db.add(session_db)
    await db.commit()

    return UploadResponse(
        session_id=session_id,
        filename=file.filename,
        row_count=row_count,
        col_count=col_count,
        file_size_mb=round(file_size / (1024 * 1024), 2),
        message="File uploaded successfully"
    )
