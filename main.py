"""
AutoML Platform — FastAPI Application Entry Point
Production-ready with lifespan events, CORS, structured logging
"""
import logging
from contextlib import asynccontextmanager

import structlog
import uvicorn
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.middleware.gzip import GZipMiddleware
from fastapi.staticfiles import StaticFiles

from app.core.config import settings
from app.core.database import engine, Base
from app.core.logging_config import configure_logging
from app.routers import upload, eda, pipeline, training, explainability, export, sessions, visualizations

configure_logging()
logger = structlog.get_logger()


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Startup and shutdown events."""
    logger.info("Starting AutoML Platform API", version=settings.VERSION)
    # Create DB tables
    async with engine.begin() as conn:
        await conn.run_sync(Base.metadata.create_all)
    # Ensure upload dirs exist
    settings.UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
    settings.MODELS_DIR.mkdir(parents=True, exist_ok=True)
    settings.EXPORTS_DIR.mkdir(parents=True, exist_ok=True)
    (settings.DATA_DIR / "charts").mkdir(parents=True, exist_ok=True)
    logger.info("Database initialized, directories ready")
    yield
    logger.info("Shutting down AutoML Platform API")


app = FastAPI(
    title="AutoML Platform API",
    description="Production-ready AutoML API with full ML pipeline",
    version=settings.VERSION,
    lifespan=lifespan,
    docs_url="/api/docs",
    redoc_url="/api/redoc",
    openapi_url="/api/openapi.json",
)

# ─── Middleware ──────────────────────────────────────────────────────────────
app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.get_allowed_origins(),
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)
app.add_middleware(GZipMiddleware, minimum_size=1000)

# ─── Routers ─────────────────────────────────────────────────────────────────
app.include_router(sessions.router, prefix="/api/sessions", tags=["Sessions"])
app.include_router(upload.router, prefix="/api/upload", tags=["Upload"])
app.include_router(eda.router, prefix="/api/sessions", tags=["EDA"])
app.include_router(pipeline.router, prefix="/api/sessions", tags=["Pipeline"])
app.include_router(training.router, prefix="/api/sessions", tags=["Training"])
app.include_router(explainability.router, prefix="/api/sessions", tags=["Explainability"])
app.include_router(export.router, prefix="/api/sessions", tags=["Export"])
app.include_router(visualizations.router, prefix="/api/sessions", tags=["Visualizations"])


@app.get("/api/health", tags=["Health"])
async def health_check():
    return {"status": "healthy", "version": settings.VERSION}


if __name__ == "__main__":
    uvicorn.run(
        "main:app",
        host=settings.HOST,
        port=settings.PORT,
        reload=settings.DEBUG,
        log_level="info",
    )
