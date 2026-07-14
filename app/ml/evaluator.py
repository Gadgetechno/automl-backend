"""
ML Metrics Evaluator.
Classification: accuracy, precision, recall, F1, ROC AUC, log_loss, confusion matrix
Regression: MAE, MSE, RMSE, R², MAPE
Clustering: silhouette, calinski_harabasz
Cross-validation support included.
"""
import warnings
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from sklearn.metrics import (
    accuracy_score, average_precision_score, classification_report,
    confusion_matrix, f1_score, log_loss, precision_score, recall_score,
    roc_auc_score, roc_curve, precision_recall_curve,
    mean_absolute_error, mean_squared_error, r2_score,
    silhouette_score, calinski_harabasz_score,
)
from sklearn.model_selection import cross_val_score

warnings.filterwarnings("ignore")


def evaluate_classification(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    y_prob: Optional[np.ndarray] = None,
    estimator: Any = None,
    X_train: Optional[np.ndarray] = None,
    y_train: Optional[np.ndarray] = None,
    cv_folds: int = 5,
) -> Dict[str, Any]:
    """Compute full classification metrics."""
    is_binary = len(np.unique(y_true)) == 2
    average = "binary" if is_binary else "weighted"

    metrics = {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision": float(precision_score(y_true, y_pred, average=average, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, average=average, zero_division=0)),
        "f1": float(f1_score(y_true, y_pred, average=average, zero_division=0)),
    }

    # ROC AUC
    if y_prob is not None:
        try:
            if is_binary:
                proba = y_prob[:, 1] if y_prob.ndim > 1 else y_prob
                metrics["roc_auc"] = float(roc_auc_score(y_true, proba))
            else:
                metrics["roc_auc"] = float(
                    roc_auc_score(y_true, y_prob, multi_class="ovr", average="weighted")
                )
        except Exception:
            metrics["roc_auc"] = None

        # Log loss
        try:
            metrics["log_loss"] = float(log_loss(y_true, y_prob))
        except Exception:
            metrics["log_loss"] = None

    # Confusion matrix
    cm = confusion_matrix(y_true, y_pred)
    metrics["confusion_matrix"] = cm.tolist()

    # ROC curve (binary only)
    if y_prob is not None and is_binary:
        try:
            proba = y_prob[:, 1] if y_prob.ndim > 1 else y_prob
            fpr, tpr, thresholds = roc_curve(y_true, proba)
            metrics["roc_curve"] = {
                "fpr": fpr.tolist(),
                "tpr": tpr.tolist(),
            }
            prec, rec, _ = precision_recall_curve(y_true, proba)
            metrics["pr_curve"] = {
                "precision": prec.tolist(),
                "recall": rec.tolist(),
            }
        except Exception:
            pass

    # Cross-validation
    if estimator is not None and X_train is not None and y_train is not None:
        try:
            cv_scores = cross_val_score(
                estimator, X_train, y_train, cv=min(cv_folds, 5), scoring="accuracy", n_jobs=-1
            )
            metrics["cv_mean"] = float(cv_scores.mean())
            metrics["cv_std"] = float(cv_scores.std())
        except Exception:
            pass

    return metrics


def evaluate_regression(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    estimator: Any = None,
    X_train: Optional[np.ndarray] = None,
    y_train: Optional[np.ndarray] = None,
    cv_folds: int = 5,
) -> Dict[str, Any]:
    """Compute full regression metrics."""
    mae = float(mean_absolute_error(y_true, y_pred))
    mse = float(mean_squared_error(y_true, y_pred))
    rmse = float(np.sqrt(mse))
    r2 = float(r2_score(y_true, y_pred))

    # MAPE
    try:
        nonzero = y_true != 0
        mape = float(np.mean(np.abs((y_true[nonzero] - y_pred[nonzero]) / y_true[nonzero])) * 100)
    except Exception:
        mape = None

    metrics = {
        "mae": mae,
        "mse": mse,
        "rmse": rmse,
        "r2": r2,
        "mape": mape,
    }

    # Residuals
    residuals = (y_true - y_pred).tolist()
    metrics["residuals"] = residuals[:500]  # Sample for plotting
    metrics["predicted"] = y_pred[:500].tolist()
    metrics["actual"] = y_true[:500].tolist()

    # Cross-validation
    if estimator is not None and X_train is not None and y_train is not None:
        try:
            cv_scores = cross_val_score(
                estimator, X_train, y_train, cv=min(cv_folds, 5), scoring="r2", n_jobs=-1
            )
            metrics["cv_mean"] = float(cv_scores.mean())
            metrics["cv_std"] = float(cv_scores.std())
        except Exception:
            pass

    return metrics


def evaluate_clustering(
    X: np.ndarray,
    labels: np.ndarray,
) -> Dict[str, Any]:
    """Compute clustering metrics."""
    metrics = {}
    unique_labels = np.unique(labels)
    n_clusters = len(unique_labels[unique_labels != -1])  # Exclude noise in DBSCAN

    metrics["n_clusters"] = int(n_clusters)

    if n_clusters >= 2:
        try:
            metrics["silhouette"] = float(silhouette_score(X, labels, sample_size=min(5000, len(X))))
        except Exception:
            metrics["silhouette"] = None
        try:
            metrics["calinski_harabasz"] = float(calinski_harabasz_score(X, labels))
        except Exception:
            metrics["calinski_harabasz"] = None

    return metrics


def get_primary_metric(task_type: str) -> str:
    """Return the primary metric name for ranking models."""
    return {
        "classification": "f1",
        "regression": "r2",
        "clustering": "silhouette",
    }.get(task_type, "f1")


def get_model_score(metrics: Dict[str, Any], task_type: str) -> float:
    """Get a single comparable score for leaderboard ranking."""
    if task_type == "classification":
        return metrics.get("f1", 0) or 0
    elif task_type == "regression":
        return metrics.get("r2", -999) or -999
    elif task_type == "clustering":
        return metrics.get("silhouette", -1) or -1
    return 0
