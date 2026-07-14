"""
Auto-detect task type (classification/regression/clustering/timeseries)
and suggest the best target column.
"""
import re
from typing import Optional, Tuple
import numpy as np
import pandas as pd


CLASSIFICATION_KEYWORDS = [
    "class", "label", "target", "category", "type", "group",
    "status", "flag", "is_", "has_", "outcome", "result",
    "survived", "churn", "fraud", "spam", "default", "approved"
]

REGRESSION_KEYWORDS = [
    "price", "cost", "salary", "income", "revenue", "age",
    "score", "rating", "count", "amount", "value", "rate",
    "temperature", "weight", "height", "distance", "time"
]

DATETIME_PATTERNS = [
    r"\d{4}-\d{2}-\d{2}",
    r"\d{2}/\d{2}/\d{4}",
    r"\d{4}/\d{2}/\d{2}",
]


def detect_task_and_target(df: pd.DataFrame) -> Tuple[str, Optional[str]]:
    """
    Heuristically detect the ML task type and target column.
    Returns (task_type, target_column).
    """
    target_col = _suggest_target_column(df)

    if target_col is None:
        # No good target found → clustering
        return "clustering", None

    task_type = _infer_task_type(df, target_col)
    return task_type, target_col


def _suggest_target_column(df: pd.DataFrame) -> Optional[str]:
    """Score each column and pick the best candidate for a target."""
    candidates = []

    for col in df.columns:
        score = 0
        col_lower = col.lower().strip()

        # Exact common target names
        if col_lower in {"target", "label", "class", "y", "output", "result"}:
            score += 100

        # Keyword match
        for kw in CLASSIFICATION_KEYWORDS + REGRESSION_KEYWORDS:
            if kw in col_lower:
                score += 20
                break

        # Prefer last column (common convention)
        if col == df.columns[-1]:
            score += 30

        # Penalize IDs / timestamps
        if any(x in col_lower for x in ["id", "uuid", "timestamp", "date", "time", "index"]):
            score -= 50

        # Penalize high-cardinality text columns
        if df[col].dtype == object and df[col].nunique() > 100:
            score -= 40

        candidates.append((col, score))

    if not candidates:
        return None

    best_col, best_score = max(candidates, key=lambda x: x[1])
    return best_col if best_score > 0 else df.columns[-1]


def _infer_task_type(df: pd.DataFrame, target_col: str) -> str:
    """Infer classification vs regression from the target column."""
    series = df[target_col].dropna()

    if series.dtype == object or series.dtype.name == "category":
        return "classification"

    n_unique = series.nunique()
    n_rows = len(series)

    # Binary or low cardinality → classification
    if n_unique == 2:
        return "classification"

    # Likely encoded classification labels (integers 0-N)
    if series.dtype in [np.int32, np.int64, np.int8, np.int16]:
        if n_unique <= 20 and n_unique / n_rows < 0.05:
            return "classification"
        return "regression"

    # Float target → regression
    if series.dtype in [np.float32, np.float64]:
        if n_unique <= 10:
            return "classification"
        return "regression"

    return "regression"


def detect_datetime_columns(df: pd.DataFrame) -> list:
    """Detect columns that look like datetimes."""
    datetime_cols = []
    for col in df.columns:
        if df[col].dtype == object:
            sample = df[col].dropna().head(20).astype(str)
            matches = sum(
                bool(re.search(pat, val))
                for val in sample
                for pat in DATETIME_PATTERNS
            )
            if matches >= len(sample) * 0.7:
                datetime_cols.append(col)
    return datetime_cols


def get_column_roles(df: pd.DataFrame, target_col: Optional[str]) -> dict:
    """Classify columns into roles: target, feature_numeric, feature_categorical, id, datetime."""
    roles = {}
    datetime_cols = detect_datetime_columns(df)

    for col in df.columns:
        col_lower = col.lower()
        if col == target_col:
            roles[col] = "target"
        elif col in datetime_cols or any(x in col_lower for x in ["date", "time", "timestamp"]):
            roles[col] = "datetime"
        elif any(x in col_lower for x in ["id", "uuid", "index", "_key"]) and df[col].nunique() == len(df):
            roles[col] = "id"
        elif df[col].dtype in [np.int32, np.int64, np.float32, np.float64]:
            roles[col] = "feature_numeric"
        else:
            roles[col] = "feature_categorical"

    return roles
