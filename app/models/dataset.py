"""SQLAlchemy ORM Models for AutoML sessions."""
import uuid
from datetime import datetime
from typing import Optional

from sqlalchemy import (
    String, Integer, Float, Boolean, DateTime, Text, JSON,
    ForeignKey, Enum as SAEnum
)
from sqlalchemy.orm import Mapped, mapped_column, relationship

from app.core.database import Base


def generate_uuid() -> str:
    return str(uuid.uuid4())


class Session(Base):
    """Represents one AutoML session (one dataset upload)."""
    __tablename__ = "sessions"

    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=generate_uuid)
    filename: Mapped[str] = mapped_column(String(255))
    file_path: Mapped[str] = mapped_column(Text)
    file_size_bytes: Mapped[int] = mapped_column(Integer, default=0)
    row_count: Mapped[int] = mapped_column(Integer, default=0)
    col_count: Mapped[int] = mapped_column(Integer, default=0)

    # Task detection
    task_type: Mapped[Optional[str]] = mapped_column(String(50), nullable=True)
    target_column: Mapped[Optional[str]] = mapped_column(String(255), nullable=True)

    # Pipeline state
    status: Mapped[str] = mapped_column(
        String(50), default="uploaded"
    )  # uploaded, eda_done, cleaned, trained, tuned, explained
    cleaned_file_path: Mapped[Optional[str]] = mapped_column(Text, nullable=True)

    # EDA Results
    eda_summary: Mapped[Optional[dict]] = mapped_column(JSON, nullable=True)

    # Cleaning config
    cleaning_config: Mapped[Optional[dict]] = mapped_column(JSON, nullable=True)
    cleaning_report: Mapped[Optional[dict]] = mapped_column(JSON, nullable=True)

    # Timestamps
    created_at: Mapped[datetime] = mapped_column(DateTime, default=datetime.utcnow)
    updated_at: Mapped[datetime] = mapped_column(
        DateTime, default=datetime.utcnow, onupdate=datetime.utcnow
    )

    # Relationships
    trained_models: Mapped[list["TrainedModel"]] = relationship(
        back_populates="session", cascade="all, delete-orphan"
    )
    training_jobs: Mapped[list["TrainingJob"]] = relationship(
        back_populates="session", cascade="all, delete-orphan"
    )


class TrainingJob(Base):
    """Background training job tracking."""
    __tablename__ = "training_jobs"

    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=generate_uuid)
    session_id: Mapped[str] = mapped_column(String(36), ForeignKey("sessions.id"))

    status: Mapped[str] = mapped_column(String(50), default="pending")
    # pending, running, completed, failed
    progress: Mapped[float] = mapped_column(Float, default=0.0)
    current_model: Mapped[Optional[str]] = mapped_column(String(100), nullable=True)
    error_message: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    total_models: Mapped[int] = mapped_column(Integer, default=0)
    completed_models: Mapped[int] = mapped_column(Integer, default=0)

    started_at: Mapped[Optional[datetime]] = mapped_column(DateTime, nullable=True)
    completed_at: Mapped[Optional[datetime]] = mapped_column(DateTime, nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime, default=datetime.utcnow)

    session: Mapped["Session"] = relationship(back_populates="training_jobs")


class TrainedModel(Base):
    """Results for one trained model."""
    __tablename__ = "trained_models"

    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=generate_uuid)
    session_id: Mapped[str] = mapped_column(String(36), ForeignKey("sessions.id"))
    job_id: Mapped[Optional[str]] = mapped_column(String(36), nullable=True)

    model_name: Mapped[str] = mapped_column(String(100))
    model_class: Mapped[str] = mapped_column(String(100))
    task_type: Mapped[str] = mapped_column(String(50))
    is_tuned: Mapped[bool] = mapped_column(Boolean, default=False)
    is_best: Mapped[bool] = mapped_column(Boolean, default=False)

    # File paths
    model_path: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    onnx_path: Mapped[Optional[str]] = mapped_column(Text, nullable=True)

    # Metrics
    metrics: Mapped[Optional[dict]] = mapped_column(JSON, nullable=True)
    feature_importance: Mapped[Optional[dict]] = mapped_column(JSON, nullable=True)
    shap_values: Mapped[Optional[dict]] = mapped_column(JSON, nullable=True)
    params: Mapped[Optional[dict]] = mapped_column(JSON, nullable=True)

    # Timing
    training_time_seconds: Mapped[Optional[float]] = mapped_column(Float, nullable=True)
    prediction_time_ms: Mapped[Optional[float]] = mapped_column(Float, nullable=True)

    created_at: Mapped[datetime] = mapped_column(DateTime, default=datetime.utcnow)

    session: Mapped["Session"] = relationship(back_populates="trained_models")
