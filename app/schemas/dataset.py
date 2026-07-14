"""Pydantic schemas for datasets and sessions."""
from datetime import datetime
from typing import Any, Dict, List, Optional
from pydantic import BaseModel, Field


# ─── Column Info ─────────────────────────────────────────────────────────────
class ColumnInfo(BaseModel):
    name: str
    dtype: str
    null_count: int
    null_pct: float
    unique_count: int
    sample_values: List[Any]
    is_numeric: bool
    is_categorical: bool
    is_datetime: bool
    min_val: Optional[float] = None
    max_val: Optional[float] = None
    mean_val: Optional[float] = None
    std_val: Optional[float] = None
    skewness: Optional[float] = None


# ─── EDA ─────────────────────────────────────────────────────────────────────
class EDAResult(BaseModel):
    session_id: str
    row_count: int
    col_count: int
    total_missing: int
    missing_pct: float
    duplicate_rows: int
    memory_usage_mb: float
    columns: List[ColumnInfo]
    correlation_matrix: Optional[Dict[str, Dict[str, float]]] = None
    task_type: Optional[str] = None
    suggested_target: Optional[str] = None
    distributions: Optional[Dict[str, Any]] = None
    outlier_summary: Optional[Dict[str, Any]] = None


# ─── Session ─────────────────────────────────────────────────────────────────
class SessionBase(BaseModel):
    id: str
    filename: str
    file_size_bytes: int
    row_count: int
    col_count: int
    status: str
    task_type: Optional[str] = None
    target_column: Optional[str] = None
    created_at: datetime

    class Config:
        from_attributes = True


class SessionDetail(SessionBase):
    eda_summary: Optional[Dict[str, Any]] = None
    cleaning_report: Optional[Dict[str, Any]] = None


class UploadResponse(BaseModel):
    session_id: str
    filename: str
    row_count: int
    col_count: int
    file_size_mb: float
    message: str


# ─── Cleaning Config ──────────────────────────────────────────────────────────
class CleaningConfig(BaseModel):
    target_column: str
    task_type: str  # classification | regression | clustering
    handle_missing: str = "auto"  # auto | mean | median | mode | drop
    handle_outliers: str = "clip"  # none | clip | remove | winsorize
    encode_categoricals: bool = True
    encoding_method: str = "auto"  # auto | onehot | label | target
    scale_features: bool = True
    scaling_method: str = "standard"  # standard | minmax | robust
    remove_duplicates: bool = True
    feature_selection: bool = False
    test_size: float = Field(default=0.2, ge=0.05, le=0.5)


class CleaningReport(BaseModel):
    original_shape: tuple
    final_shape: tuple
    rows_removed: int
    duplicates_removed: int
    missing_filled: Dict[str, int]
    outliers_handled: Dict[str, int]
    columns_encoded: List[str]
    columns_dropped: List[str]
    feature_names: List[str]
    target_name: str
    task_type: str
    transformations: List[str]
