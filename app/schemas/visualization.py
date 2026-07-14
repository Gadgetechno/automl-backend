"""Pydantic schemas for the Visualization module."""
from typing import List, Optional
from pydantic import BaseModel


class ChartMeta(BaseModel):
    name: str
    group: str
    filename: str
    url: str


class VisualizationResponse(BaseModel):
    session_id: str
    charts: List[ChartMeta]
    total: int
