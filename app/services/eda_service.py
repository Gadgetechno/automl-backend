"""
EDA Service — Exploratory Data Analysis for uploaded CSV/Excel files.
Computes per-column statistics, correlations, outlier detection, and distributions.
"""
import asyncio
import json
import logging
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------

def _safe_float(val) -> Optional[float]:
    """Convert a value to Python float, returning None on failure."""
    try:
        f = float(val)
        if np.isnan(f) or np.isinf(f):
            return None
        return f
    except Exception:
        return None


def _load_dataframe(file_path: str) -> pd.DataFrame:
    """Load a CSV or Excel file into a DataFrame."""
    path = Path(file_path)
    suffix = path.suffix.lower()
    if suffix == ".csv":
        # Try common encodings
        for enc in ("utf-8", "latin-1", "cp1252"):
            try:
                return pd.read_csv(file_path, encoding=enc, low_memory=False)
            except UnicodeDecodeError:
                continue
        return pd.read_csv(file_path, encoding="utf-8", errors="replace", low_memory=False)
    elif suffix in (".xlsx", ".xls"):
        return pd.read_excel(file_path, engine="openpyxl" if suffix == ".xlsx" else "xlrd")
    else:
        raise ValueError(f"Unsupported file extension: {suffix}")


def _compute_column_stats(df: pd.DataFrame) -> List[Dict[str, Any]]:
    """Compute per-column statistics for every column in the DataFrame."""
    columns_info: List[Dict[str, Any]] = []

    for col in df.columns:
        series = df[col]
        null_count = int(series.isna().sum())
        null_pct = round(null_count / len(series) * 100, 4) if len(series) > 0 else 0.0
        unique_count = int(series.nunique(dropna=True))

        # Sample values (up to 5 non-null)
        sample_raw = series.dropna().head(5).tolist()
        sample_values: List[Any] = []
        for v in sample_raw:
            if isinstance(v, (np.integer,)):
                sample_values.append(int(v))
            elif isinstance(v, (np.floating,)):
                sample_values.append(None if np.isnan(v) else float(v))
            else:
                sample_values.append(str(v) if not isinstance(v, (bool, int, float, str)) else v)

        # Type flags
        is_numeric = pd.api.types.is_numeric_dtype(series)
        is_datetime = pd.api.types.is_datetime64_any_dtype(series)
        is_categorical = (not is_numeric and not is_datetime)

        # Try to coerce object to datetime
        if series.dtype == object and not is_datetime:
            try:
                parsed = pd.to_datetime(series, infer_datetime_format=True, errors="coerce")
                if parsed.notna().sum() / max(len(series), 1) >= 0.7:
                    is_datetime = True
                    is_categorical = False
            except Exception:
                pass

        # Numeric descriptives
        min_val: Optional[float] = None
        max_val: Optional[float] = None
        mean_val: Optional[float] = None
        std_val: Optional[float] = None
        skewness: Optional[float] = None

        if is_numeric:
            numeric_series = pd.to_numeric(series, errors="coerce").dropna()
            if len(numeric_series) > 0:
                min_val = _safe_float(numeric_series.min())
                max_val = _safe_float(numeric_series.max())
                mean_val = _safe_float(numeric_series.mean())
                std_val = _safe_float(numeric_series.std())
                try:
                    skewness = _safe_float(numeric_series.skew())
                except Exception:
                    skewness = None

        columns_info.append({
            "name": col,
            "dtype": str(series.dtype),
            "null_count": null_count,
            "null_pct": null_pct,
            "unique_count": unique_count,
            "sample_values": sample_values,
            "is_numeric": is_numeric,
            "is_categorical": is_categorical,
            "is_datetime": is_datetime,
            "min_val": min_val,
            "max_val": max_val,
            "mean_val": mean_val,
            "std_val": std_val,
            "skewness": skewness,
        })

    return columns_info


def _compute_correlation_matrix(df: pd.DataFrame) -> Optional[Dict[str, Dict[str, float]]]:
    """Compute Pearson correlation matrix for numeric columns."""
    numeric_df = df.select_dtypes(include=[np.number])
    if numeric_df.shape[1] < 2:
        return None
    try:
        corr = numeric_df.corr(method="pearson")
        # Replace NaN with None for JSON safety
        result: Dict[str, Dict[str, float]] = {}
        for col in corr.columns:
            result[col] = {}
            for row in corr.index:
                v = corr.loc[row, col]
                result[col][row] = None if (np.isnan(v) or np.isinf(v)) else round(float(v), 6)
        return result
    except Exception as exc:
        logger.warning("Correlation computation failed: %s", exc)
        return None


def _detect_outliers_iqr(df: pd.DataFrame) -> Dict[str, Any]:
    """Detect outliers using the IQR method for all numeric columns."""
    summary: Dict[str, Any] = {}
    numeric_df = df.select_dtypes(include=[np.number])

    for col in numeric_df.columns:
        series = numeric_df[col].dropna()
        if len(series) < 4:
            continue
        q1 = float(series.quantile(0.25))
        q3 = float(series.quantile(0.75))
        iqr = q3 - q1
        lower_bound = q1 - 1.5 * iqr
        upper_bound = q3 + 1.5 * iqr
        outlier_mask = (series < lower_bound) | (series > upper_bound)
        outlier_count = int(outlier_mask.sum())
        outlier_pct = round(outlier_count / len(series) * 100, 4)

        summary[col] = {
            "outlier_count": outlier_count,
            "outlier_pct": outlier_pct,
            "lower_bound": round(lower_bound, 6),
            "upper_bound": round(upper_bound, 6),
            "q1": round(q1, 6),
            "q3": round(q3, 6),
            "iqr": round(iqr, 6),
        }

    return summary


def _compute_distributions(df: pd.DataFrame) -> Dict[str, Any]:
    """
    Compute distribution data for each column:
    - Numeric columns: histogram bins and counts (up to 30 bins)
    - Categorical/boolean columns: top-20 value counts
    """
    distributions: Dict[str, Any] = {}

    for col in df.columns:
        series = df[col].dropna()
        if len(series) == 0:
            distributions[col] = {"type": "empty", "data": []}
            continue

        if pd.api.types.is_numeric_dtype(series):
            try:
                numeric_series = pd.to_numeric(series, errors="coerce").dropna()
                n_bins = min(30, max(5, int(np.sqrt(len(numeric_series)))))
                counts, bin_edges = np.histogram(numeric_series, bins=n_bins)
                bin_centers = [(bin_edges[i] + bin_edges[i + 1]) / 2 for i in range(len(bin_edges) - 1)]
                distributions[col] = {
                    "type": "histogram",
                    "bins": [round(float(b), 6) for b in bin_centers],
                    "counts": [int(c) for c in counts],
                    "bin_edges": [round(float(e), 6) for e in bin_edges.tolist()],
                }
            except Exception as exc:
                logger.warning("Histogram failed for column '%s': %s", col, exc)
                distributions[col] = {"type": "error", "data": []}
        else:
            try:
                # Try datetime detection
                if pd.api.types.is_datetime64_any_dtype(series):
                    distributions[col] = {"type": "datetime", "data": []}
                    continue
                # Categorical value counts (top 20)
                vc = series.astype(str).value_counts().head(20)
                distributions[col] = {
                    "type": "categorical",
                    "labels": vc.index.tolist(),
                    "counts": [int(c) for c in vc.values.tolist()],
                }
            except Exception as exc:
                logger.warning("Value counts failed for column '%s': %s", col, exc)
                distributions[col] = {"type": "error", "data": []}

    return distributions


def _run_eda_sync(file_path: str, session_id: str) -> dict:
    """Synchronous core EDA computation (offloaded to thread pool)."""
    df = _load_dataframe(file_path)

    row_count = len(df)
    col_count = len(df.columns)
    total_missing = int(df.isna().sum().sum())
    total_cells = row_count * col_count
    missing_pct = round(total_missing / total_cells * 100, 4) if total_cells > 0 else 0.0
    duplicate_rows = int(df.duplicated().sum())
    memory_usage_mb = round(df.memory_usage(deep=True).sum() / (1024 ** 2), 4)

    columns_stats = _compute_column_stats(df)
    correlation_matrix = _compute_correlation_matrix(df)
    outlier_summary = _detect_outliers_iqr(df)
    distributions = _compute_distributions(df)

    # Auto-detect task type and suggested target
    from app.ml.detector import detect_task_and_target
    try:
        task_type, suggested_target = detect_task_and_target(df)
    except Exception:
        task_type = None
        suggested_target = None

    return {
        "session_id": session_id,
        "row_count": row_count,
        "col_count": col_count,
        "total_missing": total_missing,
        "missing_pct": missing_pct,
        "duplicate_rows": duplicate_rows,
        "memory_usage_mb": memory_usage_mb,
        "columns": columns_stats,
        "correlation_matrix": correlation_matrix,
        "outlier_summary": outlier_summary,
        "distributions": distributions,
        "task_type": task_type,
        "suggested_target": suggested_target,
    }


# ---------------------------------------------------------------------------
# Public async API
# ---------------------------------------------------------------------------

async def run_eda(file_path: str, session_id: str) -> dict:
    """
    Run full EDA on a CSV/Excel file and return a result dict matching EDAResult schema.

    This function offloads the CPU-bound pandas work to a thread-pool executor
    so it never blocks the asyncio event loop.
    """
    loop = asyncio.get_event_loop()
    result = await loop.run_in_executor(None, _run_eda_sync, file_path, session_id)
    return result
