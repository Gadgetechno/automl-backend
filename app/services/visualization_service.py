"""
Visualization Service — Generates all charts using Matplotlib & Seaborn.
Charts are saved as 300 DPI PNG files in a per-session directory.
Handles Classification, Regression, and Clustering automatically.
"""
import io
import logging
import warnings
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import joblib
import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")

logger = logging.getLogger(__name__)

# ── Lazy matplotlib setup (non-interactive backend) ─────────────────────────
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from matplotlib.colors import LinearSegmentedColormap
import seaborn as sns

# ── Design constants ─────────────────────────────────────────────────────────
BRAND_PURPLE  = "#8B5CF6"
BRAND_BLUE    = "#3B82F6"
ACCENT_CYAN   = "#06B6D4"
ACCENT_PINK   = "#EC4899"
ACCENT_GREEN  = "#10B981"
ACCENT_ORANGE = "#F59E0B"
DARK_BG       = "#0A0A0F"
CARD_BG       = "#111118"
GRID_COLOR    = "#1E1E2E"
TEXT_COLOR    = "#E2E8F0"
TEXT_MUTED    = "#6B7280"

PALETTE = [BRAND_PURPLE, BRAND_BLUE, ACCENT_CYAN, ACCENT_PINK,
           ACCENT_GREEN, ACCENT_ORANGE, "#F43F5E", "#A78BFA",
           "#34D399", "#FCD34D", "#60A5FA", "#FB923C"]

def _setup_style():
    """Apply consistent dark premium style to all charts."""
    plt.rcParams.update({
        "figure.facecolor":    DARK_BG,
        "axes.facecolor":      CARD_BG,
        "axes.edgecolor":      GRID_COLOR,
        "axes.labelcolor":     TEXT_COLOR,
        "axes.titlecolor":     TEXT_COLOR,
        "axes.titlesize":      14,
        "axes.titleweight":    "bold",
        "axes.labelsize":      11,
        "axes.grid":           True,
        "grid.color":          GRID_COLOR,
        "grid.linewidth":      0.6,
        "text.color":          TEXT_COLOR,
        "xtick.color":         TEXT_MUTED,
        "ytick.color":         TEXT_MUTED,
        "xtick.labelsize":     9,
        "ytick.labelsize":     9,
        "legend.facecolor":    CARD_BG,
        "legend.edgecolor":    GRID_COLOR,
        "legend.labelcolor":   TEXT_COLOR,
        "legend.fontsize":     9,
        "figure.titlesize":    16,
        "figure.titleweight":  "bold",
        "font.family":         "DejaVu Sans",
        "savefig.facecolor":   DARK_BG,
        "savefig.edgecolor":   DARK_BG,
    })


def _save(fig: plt.Figure, path: Path, dpi: int = 150) -> str:
    """Save figure and close it. Returns path string."""
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(str(path), dpi=dpi, bbox_inches="tight", facecolor=fig.get_facecolor())
    plt.close(fig)
    return str(path)


def _brand_cmap():
    return LinearSegmentedColormap.from_list("brand", [DARK_BG, BRAND_PURPLE, ACCENT_CYAN])


# ═══════════════════════════════════════════════════════════════════════════════
# DATASET / EDA CHARTS
# ═══════════════════════════════════════════════════════════════════════════════

def chart_missing_values_bar(df: pd.DataFrame, out: Path) -> Optional[str]:
    missing = df.isnull().sum()
    missing = missing[missing > 0].sort_values(ascending=False)
    if missing.empty:
        return None

    _setup_style()
    fig, ax = plt.subplots(figsize=(12, 5))
    pct = (missing / len(df) * 100)
    bars = ax.bar(missing.index, pct.values, color=BRAND_PURPLE, alpha=0.85, edgecolor=GRID_COLOR, linewidth=0.5)
    ax.set_title("Missing Values by Feature (%)", pad=15)
    ax.set_xlabel("Features")
    ax.set_ylabel("Missing %")
    ax.set_ylim(0, max(pct.values) * 1.2)
    plt.xticks(rotation=45, ha="right")
    for bar, val in zip(bars, pct.values):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.3,
                f"{val:.1f}%", ha="center", va="bottom", fontsize=8, color=TEXT_COLOR)
    fig.tight_layout()
    return _save(fig, out)


def chart_missing_heatmap(df: pd.DataFrame, out: Path) -> Optional[str]:
    missing = df.isnull().sum()
    missing = missing[missing > 0]
    if missing.empty:
        return None

    _setup_style()
    sample = df[missing.index].head(100).isnull().astype(int)
    fig, ax = plt.subplots(figsize=(max(8, len(missing) * 0.6), 5))
    sns.heatmap(sample.T, ax=ax, cmap="RdPu", cbar=False,
                linewidths=0.3, linecolor=DARK_BG,
                yticklabels=True, xticklabels=False)
    ax.set_title("Missing Values Heatmap (first 100 rows)", pad=15)
    ax.set_ylabel("Feature")
    ax.set_xlabel("Samples →")
    fig.tight_layout()
    return _save(fig, out)


def chart_dtype_distribution(df: pd.DataFrame, out: Path) -> str:
    _setup_style()
    dtype_counts: Dict[str, int] = {}
    for col in df.columns:
        if pd.api.types.is_numeric_dtype(df[col]):
            k = "Numeric"
        elif pd.api.types.is_datetime64_any_dtype(df[col]):
            k = "DateTime"
        else:
            k = "Categorical"
        dtype_counts[k] = dtype_counts.get(k, 0) + 1

    labels = list(dtype_counts.keys())
    sizes  = list(dtype_counts.values())
    colors = [BRAND_PURPLE, ACCENT_CYAN, ACCENT_PINK][:len(labels)]

    fig, ax = plt.subplots(figsize=(7, 6))
    wedges, texts, autotexts = ax.pie(
        sizes, labels=labels, colors=colors,
        autopct="%1.1f%%", startangle=140,
        pctdistance=0.82, wedgeprops=dict(edgecolor=DARK_BG, linewidth=2)
    )
    for t in texts + autotexts:
        t.set_color(TEXT_COLOR)
    ax.set_title("Data Type Distribution", pad=15)
    fig.tight_layout()
    return _save(fig, out)


def chart_class_distribution(df: pd.DataFrame, target_col: str, out: Path) -> Optional[str]:
    if target_col not in df.columns:
        return None
    _setup_style()
    counts = df[target_col].value_counts().head(20)
    fig, ax = plt.subplots(figsize=(max(8, len(counts) * 0.7), 5))
    bars = ax.bar(counts.index.astype(str), counts.values,
                  color=PALETTE[:len(counts)], edgecolor=DARK_BG, linewidth=0.5)
    ax.set_title(f"Class Distribution — {target_col}", pad=15)
    ax.set_xlabel("Class")
    ax.set_ylabel("Count")
    for bar, val in zip(bars, counts.values):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.5,
                str(val), ha="center", va="bottom", fontsize=8, color=TEXT_COLOR)
    plt.xticks(rotation=45, ha="right")
    fig.tight_layout()
    return _save(fig, out)


def chart_numerical_histograms(df: pd.DataFrame, out: Path) -> Optional[str]:
    num_cols = df.select_dtypes(include=np.number).columns.tolist()[:16]
    if not num_cols:
        return None
    _setup_style()
    n_cols = 4
    n_rows = (len(num_cols) + n_cols - 1) // n_cols
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(16, n_rows * 3))
    axes = np.array(axes).flatten()
    for i, col in enumerate(num_cols):
        ax = axes[i]
        data = df[col].dropna()
        ax.hist(data, bins=30, color=BRAND_PURPLE, alpha=0.8, edgecolor=DARK_BG, linewidth=0.3)
        ax.set_title(col, fontsize=9, pad=4)
        ax.set_xlabel("")
        ax.tick_params(labelsize=7)
    for i in range(len(num_cols), len(axes)):
        axes[i].set_visible(False)
    fig.suptitle("Numerical Feature Distributions", y=1.01, fontsize=14, fontweight="bold", color=TEXT_COLOR)
    fig.tight_layout()
    return _save(fig, out)


def chart_boxplots(df: pd.DataFrame, out: Path) -> Optional[str]:
    num_cols = df.select_dtypes(include=np.number).columns.tolist()[:12]
    if not num_cols:
        return None
    _setup_style()
    fig, ax = plt.subplots(figsize=(max(10, len(num_cols) * 0.9), 6))
    data_to_plot = [df[col].dropna().values for col in num_cols]
    bp = ax.boxplot(data_to_plot, patch_artist=True, notch=False,
                    medianprops=dict(color=ACCENT_CYAN, linewidth=2))
    for patch, color in zip(bp["boxes"], PALETTE):
        patch.set_facecolor(color)
        patch.set_alpha(0.7)
    for element in ["whiskers", "fliers", "caps"]:
        for item in bp[element]:
            item.set_color(TEXT_MUTED)
    ax.set_xticklabels(num_cols, rotation=45, ha="right", fontsize=9)
    ax.set_title("Feature Boxplots — Outlier Overview", pad=15)
    ax.set_ylabel("Value")
    fig.tight_layout()
    return _save(fig, out)


def chart_correlation_heatmap(df: pd.DataFrame, out: Path) -> Optional[str]:
    num_df = df.select_dtypes(include=np.number)
    if num_df.shape[1] < 2:
        return None
    _setup_style()
    corr = num_df.corr()
    mask = np.triu(np.ones_like(corr, dtype=bool))
    fig, ax = plt.subplots(figsize=(max(8, len(corr) * 0.65), max(7, len(corr) * 0.6)))
    cmap = sns.diverging_palette(270, 180, s=80, l=45, as_cmap=True)
    sns.heatmap(corr, mask=mask, ax=ax, cmap=cmap, annot=len(corr) <= 15,
                fmt=".2f", annot_kws={"size": 7}, vmin=-1, vmax=1,
                linewidths=0.5, linecolor=DARK_BG,
                cbar_kws={"shrink": 0.8})
    ax.set_title("Correlation Heatmap", pad=15)
    ax.tick_params(axis="x", rotation=45)
    fig.tight_layout()
    return _save(fig, out)


def chart_feature_distribution_grid(df: pd.DataFrame, target_col: Optional[str], out: Path) -> Optional[str]:
    """KDE distributions of numeric features coloured by target (classification) or plain."""
    num_cols = df.select_dtypes(include=np.number).columns.tolist()
    if target_col and target_col in num_cols:
        num_cols = [c for c in num_cols if c != target_col]
    num_cols = num_cols[:9]
    if not num_cols:
        return None
    _setup_style()
    n_cols = 3
    n_rows = (len(num_cols) + n_cols - 1) // n_cols
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(15, n_rows * 3.2))
    axes = np.array(axes).flatten()

    has_target = (target_col and target_col in df.columns
                  and df[target_col].nunique() <= 10)

    for i, col in enumerate(num_cols):
        ax = axes[i]
        if has_target:
            for j, cls in enumerate(df[target_col].unique()):
                subset = df[df[target_col] == cls][col].dropna()
                if len(subset) > 1:
                    subset.plot.kde(ax=ax, color=PALETTE[j % len(PALETTE)],
                                    label=str(cls), linewidth=1.8)
            ax.legend(fontsize=7)
        else:
            df[col].dropna().plot.kde(ax=ax, color=BRAND_PURPLE, linewidth=2)
        ax.set_title(col, fontsize=9, pad=4)
        ax.set_xlabel("")
        ax.tick_params(labelsize=7)
    for i in range(len(num_cols), len(axes)):
        axes[i].set_visible(False)
    fig.suptitle("Feature Distribution Grid", y=1.01, fontsize=14, fontweight="bold", color=TEXT_COLOR)
    fig.tight_layout()
    return _save(fig, out)


# ═══════════════════════════════════════════════════════════════════════════════
# REGRESSION CHARTS
# ═══════════════════════════════════════════════════════════════════════════════

def chart_actual_vs_predicted(y_true, y_pred, model_name: str, out: Path) -> str:
    _setup_style()
    fig, ax = plt.subplots(figsize=(8, 7))
    ax.scatter(y_true, y_pred, alpha=0.45, color=BRAND_PURPLE, s=18, edgecolors="none")
    mn = min(float(np.min(y_true)), float(np.min(y_pred)))
    mx = max(float(np.max(y_true)), float(np.max(y_pred)))
    ax.plot([mn, mx], [mn, mx], color=ACCENT_CYAN, linewidth=2, linestyle="--", label="Perfect Fit")
    # Trend line
    z = np.polyfit(y_true, y_pred, 1)
    p = np.poly1d(z)
    xs = np.linspace(mn, mx, 200)
    ax.plot(xs, p(xs), color=ACCENT_PINK, linewidth=1.5, linestyle="-", label="Trend")
    ax.set_xlabel("Actual Values")
    ax.set_ylabel("Predicted Values")
    ax.set_title(f"Actual vs Predicted — {model_name}", pad=15)
    ax.legend()
    fig.tight_layout()
    return _save(fig, out)


def chart_residuals(y_true, y_pred, model_name: str, out: Path) -> str:
    _setup_style()
    residuals = np.array(y_pred) - np.array(y_true)
    fig, axes = plt.subplots(1, 2, figsize=(14, 6))

    # Residuals vs predicted
    axes[0].scatter(y_pred, residuals, alpha=0.4, color=BRAND_PURPLE, s=16, edgecolors="none")
    axes[0].axhline(0, color=ACCENT_CYAN, linewidth=2, linestyle="--")
    axes[0].set_xlabel("Predicted Values")
    axes[0].set_ylabel("Residuals")
    axes[0].set_title("Residuals vs Predicted")

    # Residual distribution
    axes[1].hist(residuals, bins=40, color=BRAND_PURPLE, alpha=0.8, edgecolor=DARK_BG, linewidth=0.3, density=True)
    from scipy.stats import norm
    try:
        mu, std = norm.fit(residuals)
        xr = np.linspace(residuals.min(), residuals.max(), 200)
        axes[1].plot(xr, norm.pdf(xr, mu, std), color=ACCENT_CYAN, linewidth=2, label="Normal fit")
        axes[1].legend()
    except Exception:
        pass
    axes[1].set_xlabel("Residual Value")
    axes[1].set_ylabel("Density")
    axes[1].set_title("Residual Distribution")

    fig.suptitle(f"Residual Analysis — {model_name}", fontsize=14, fontweight="bold", color=TEXT_COLOR)
    fig.tight_layout()
    return _save(fig, out)


def chart_prediction_error(y_true, y_pred, model_name: str, out: Path) -> str:
    _setup_style()
    errors = np.abs(np.array(y_pred) - np.array(y_true))
    sorted_idx = np.argsort(y_true)

    fig, ax = plt.subplots(figsize=(12, 5))
    ax.fill_between(range(len(sorted_idx)),
                    np.array(y_true)[sorted_idx] - errors[sorted_idx],
                    np.array(y_true)[sorted_idx] + errors[sorted_idx],
                    alpha=0.25, color=BRAND_PURPLE, label="Error band")
    ax.plot(range(len(sorted_idx)), np.array(y_true)[sorted_idx],
            color=ACCENT_CYAN, linewidth=1.5, label="Actual")
    ax.plot(range(len(sorted_idx)), np.array(y_pred)[sorted_idx],
            color=ACCENT_PINK, linewidth=1.5, linestyle="--", label="Predicted")
    ax.set_xlabel("Sample (sorted by actual value)")
    ax.set_ylabel("Value")
    ax.set_title(f"Prediction Error Plot — {model_name}", pad=15)
    ax.legend()
    fig.tight_layout()
    return _save(fig, out)


# ═══════════════════════════════════════════════════════════════════════════════
# CLASSIFICATION CHARTS
# ═══════════════════════════════════════════════════════════════════════════════

def chart_confusion_matrix(y_true, y_pred, class_names: List[str], model_name: str, out: Path) -> str:
    from sklearn.metrics import confusion_matrix
    _setup_style()
    cm = confusion_matrix(y_true, y_pred)
    cm_norm = cm.astype(float) / cm.sum(axis=1, keepdims=True)

    fig, axes = plt.subplots(1, 2, figsize=(14, 6))
    cmap = LinearSegmentedColormap.from_list("cm", [DARK_BG, BRAND_PURPLE, ACCENT_CYAN])

    for ax, data, title in zip(axes, [cm, cm_norm], ["Counts", "Normalized"]):
        fmt = "d" if title == "Counts" else ".2f"
        sns.heatmap(data, ax=ax, annot=True, fmt=fmt, cmap=cmap,
                    xticklabels=class_names, yticklabels=class_names,
                    linewidths=0.5, linecolor=DARK_BG,
                    annot_kws={"size": max(7, 12 - len(class_names))})
        ax.set_title(f"Confusion Matrix ({title})")
        ax.set_xlabel("Predicted")
        ax.set_ylabel("Actual")

    fig.suptitle(f"Confusion Matrix — {model_name}", fontsize=14, fontweight="bold", color=TEXT_COLOR)
    fig.tight_layout()
    return _save(fig, out)


def chart_roc_curve(y_true, y_prob, class_names: List[str], model_name: str, out: Path) -> Optional[str]:
    try:
        from sklearn.metrics import roc_curve, auc
        from sklearn.preprocessing import label_binarize
        _setup_style()
        fig, ax = plt.subplots(figsize=(8, 7))
        n_classes = len(class_names)

        if n_classes == 2:
            prob = y_prob[:, 1] if y_prob.ndim == 2 else y_prob
            fpr, tpr, _ = roc_curve(y_true, prob)
            roc_auc = auc(fpr, tpr)
            ax.plot(fpr, tpr, color=BRAND_PURPLE, linewidth=2.5,
                    label=f"ROC (AUC = {roc_auc:.3f})")
        else:
            y_bin = label_binarize(y_true, classes=list(range(n_classes)))
            for i, cls in enumerate(class_names[:6]):
                fpr, tpr, _ = roc_curve(y_bin[:, i], y_prob[:, i])
                roc_auc = auc(fpr, tpr)
                ax.plot(fpr, tpr, color=PALETTE[i], linewidth=1.8,
                        label=f"{cls} (AUC={roc_auc:.2f})")

        ax.plot([0, 1], [0, 1], color=TEXT_MUTED, linestyle="--", linewidth=1.2, label="Random")
        ax.set_xlabel("False Positive Rate")
        ax.set_ylabel("True Positive Rate")
        ax.set_title(f"ROC Curve — {model_name}", pad=15)
        ax.legend(loc="lower right")
        fig.tight_layout()
        return _save(fig, out)
    except Exception as e:
        logger.warning("ROC curve failed: %s", e)
        return None


def chart_precision_recall(y_true, y_prob, model_name: str, out: Path) -> Optional[str]:
    try:
        from sklearn.metrics import precision_recall_curve, average_precision_score
        _setup_style()
        fig, ax = plt.subplots(figsize=(8, 7))
        prob = y_prob[:, 1] if y_prob.ndim == 2 else y_prob
        prec, rec, _ = precision_recall_curve(y_true, prob)
        ap = average_precision_score(y_true, prob)
        ax.plot(rec, prec, color=BRAND_PURPLE, linewidth=2.5,
                label=f"PR Curve (AP = {ap:.3f})")
        ax.axhline(y=np.mean(y_true == 1), color=TEXT_MUTED, linestyle="--", label="Baseline")
        ax.set_xlabel("Recall")
        ax.set_ylabel("Precision")
        ax.set_title(f"Precision-Recall Curve — {model_name}", pad=15)
        ax.legend()
        fig.tight_layout()
        return _save(fig, out)
    except Exception as e:
        logger.warning("PR curve failed: %s", e)
        return None


def chart_classwise_accuracy(y_true, y_pred, class_names: List[str], model_name: str, out: Path) -> str:
    from sklearn.metrics import confusion_matrix
    _setup_style()
    cm = confusion_matrix(y_true, y_pred)
    cls_acc = cm.diagonal() / cm.sum(axis=1)
    fig, ax = plt.subplots(figsize=(max(8, len(class_names) * 0.8), 5))
    bars = ax.bar(class_names[:len(cls_acc)], cls_acc * 100,
                  color=PALETTE[:len(cls_acc)], edgecolor=DARK_BG, linewidth=0.5)
    for bar, val in zip(bars, cls_acc):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.5,
                f"{val*100:.1f}%", ha="center", va="bottom", fontsize=8, color=TEXT_COLOR)
    ax.set_ylim(0, 115)
    ax.set_xlabel("Class")
    ax.set_ylabel("Accuracy (%)")
    ax.set_title(f"Class-wise Accuracy — {model_name}", pad=15)
    plt.xticks(rotation=45, ha="right")
    fig.tight_layout()
    return _save(fig, out)


# ═══════════════════════════════════════════════════════════════════════════════
# FEATURE IMPORTANCE CHARTS
# ═══════════════════════════════════════════════════════════════════════════════

def chart_feature_importance_bar(fi: Dict[str, float], model_name: str, out: Path) -> str:
    _setup_style()
    items = sorted(fi.items(), key=lambda x: abs(x[1]), reverse=True)[:20]
    names, vals = zip(*items)
    colors = [BRAND_PURPLE if v >= 0 else ACCENT_PINK for v in vals]
    fig, ax = plt.subplots(figsize=(10, max(5, len(names) * 0.4)))
    bars = ax.barh(list(reversed(names)), list(reversed(vals)),
                   color=list(reversed(colors)), edgecolor=DARK_BG, linewidth=0.4)
    ax.set_xlabel("Importance Score")
    ax.set_title(f"Feature Importance — {model_name}", pad=15)
    ax.axvline(0, color=TEXT_MUTED, linewidth=0.8)
    fig.tight_layout()
    return _save(fig, out)


# ═══════════════════════════════════════════════════════════════════════════════
# MODEL COMPARISON CHARTS
# ═══════════════════════════════════════════════════════════════════════════════

def chart_model_comparison(models_data: List[Dict], task_type: str, out: Path) -> str:
    """Bar charts comparing all models on multiple metrics."""
    _setup_style()

    if task_type == "classification":
        metrics = ["accuracy", "f1", "precision", "recall", "roc_auc"]
        display = ["Accuracy", "F1", "Precision", "Recall", "ROC AUC"]
    elif task_type == "regression":
        metrics = ["r2", "mae", "rmse"]
        display = ["R²", "MAE", "RMSE"]
    else:
        metrics = ["silhouette"]
        display = ["Silhouette"]

    available = [m for m in metrics if any(d["metrics"].get(m) is not None for d in models_data)]
    if not available:
        available = metrics[:3]
        display = display[:3]

    n_metrics = len(available)
    fig, axes = plt.subplots(1, n_metrics, figsize=(max(12, n_metrics * 5), 6))
    if n_metrics == 1:
        axes = [axes]

    names = [d["model_name"] for d in models_data]
    short_names = [n[:14] + "…" if len(n) > 15 else n for n in names]

    for ax, metric, label in zip(axes, available, display[:len(available)]):
        vals = [float(d["metrics"].get(metric, 0) or 0) for d in models_data]
        bar_colors = [BRAND_PURPLE if v == max(vals) else BRAND_BLUE for v in vals]
        bars = ax.bar(short_names, vals, color=bar_colors, edgecolor=DARK_BG, linewidth=0.4)
        ax.set_title(label, fontsize=12)
        ax.set_ylabel(label)
        ax.tick_params(axis="x", rotation=60, labelsize=8)
        for bar, val in zip(bars, vals):
            ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + abs(bar.get_height()) * 0.01,
                    f"{val:.3f}", ha="center", va="bottom", fontsize=7, color=TEXT_COLOR)

    fig.suptitle("Model Comparison", fontsize=15, fontweight="bold", color=TEXT_COLOR)
    fig.tight_layout()
    return _save(fig, out)


def chart_training_time_comparison(models_data: List[Dict], out: Path) -> str:
    _setup_style()
    names = [d["model_name"][:12] for d in models_data]
    times = [float(d.get("training_time_seconds", 0) or 0) for d in models_data]
    inf_times = [float(d.get("prediction_time_ms", 0) or 0) for d in models_data]

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    axes[0].bar(names, times, color=BRAND_PURPLE, edgecolor=DARK_BG, linewidth=0.4)
    axes[0].set_title("Training Time (seconds)")
    axes[0].set_ylabel("Seconds")
    axes[0].tick_params(axis="x", rotation=45, labelsize=8)

    axes[1].bar(names, inf_times, color=ACCENT_CYAN, edgecolor=DARK_BG, linewidth=0.4)
    axes[1].set_title("Inference Time (ms per batch)")
    axes[1].set_ylabel("Milliseconds")
    axes[1].tick_params(axis="x", rotation=45, labelsize=8)

    fig.suptitle("Training & Inference Time Comparison", fontsize=14, fontweight="bold", color=TEXT_COLOR)
    fig.tight_layout()
    return _save(fig, out)


# ═══════════════════════════════════════════════════════════════════════════════
# SHAP CHARTS
# ═══════════════════════════════════════════════════════════════════════════════

def chart_shap_summary(shap_data: Dict, feature_names: List[str], model_name: str, out: Path) -> Optional[str]:
    if not shap_data:
        return None
    try:
        _setup_style()
        fi = shap_data.get("feature_importance", {})
        if not fi:
            return None
        items = sorted(fi.items(), key=lambda x: abs(x[1]), reverse=True)[:15]
        names, vals = zip(*items)
        vals_norm = [v / max(abs(v) for v in vals) for v in vals]

        fig, ax = plt.subplots(figsize=(10, max(5, len(names) * 0.45)))
        cmap = plt.cm.get_cmap("RdPu")
        colors = [cmap(abs(v)) for v in vals_norm]
        bars = ax.barh(list(reversed(names)), list(reversed([abs(v) for v in vals])),
                       color=list(reversed(colors)), edgecolor=DARK_BG, linewidth=0.4)
        ax.set_xlabel("Mean |SHAP value|")
        ax.set_title(f"SHAP Feature Importance — {model_name}", pad=15)
        sm = plt.cm.ScalarMappable(cmap=cmap, norm=plt.Normalize(0, 1))
        sm.set_array([])
        fig.colorbar(sm, ax=ax, label="Normalized Importance", shrink=0.8)
        fig.tight_layout()
        return _save(fig, out)
    except Exception as e:
        logger.warning("SHAP summary chart failed: %s", e)
        return None


def chart_shap_bar(shap_data: Dict, model_name: str, out: Path) -> Optional[str]:
    if not shap_data:
        return None
    try:
        _setup_style()
        fi = shap_data.get("feature_importance", {})
        if not fi:
            return None
        items = sorted(fi.items(), key=lambda x: x[1], reverse=True)[:15]
        names, vals = zip(*items)
        colors = [BRAND_PURPLE if v >= 0 else ACCENT_PINK for v in vals]

        fig, ax = plt.subplots(figsize=(10, max(5, len(names) * 0.42)))
        ax.barh(list(reversed(names)), list(reversed(vals)),
                color=list(reversed(colors)), edgecolor=DARK_BG, linewidth=0.4)
        ax.axvline(0, color=TEXT_MUTED, linewidth=0.8)
        ax.set_xlabel("SHAP Value")
        ax.set_title(f"SHAP Bar Chart — {model_name}", pad=15)
        fig.tight_layout()
        return _save(fig, out)
    except Exception as e:
        logger.warning("SHAP bar chart failed: %s", e)
        return None


# ═══════════════════════════════════════════════════════════════════════════════
# MAIN ORCHESTRATOR
# ═══════════════════════════════════════════════════════════════════════════════

def generate_all_charts(
    session_id: str,
    charts_dir: Path,
    df: pd.DataFrame,
    task_type: str,
    target_col: Optional[str],
    models_data: List[Dict],
    best_model_data: Optional[Dict],
    npz_path: Optional[str],
    shap_data: Optional[Dict],
) -> List[Dict[str, str]]:
    """
    Generate all applicable charts and return a list of:
      {"name": ..., "group": ..., "path": ..., "filename": ...}
    Failures in individual charts are silently skipped.
    """
    charts_dir.mkdir(parents=True, exist_ok=True)
    generated: List[Dict[str, str]] = []

    def try_add(name: str, group: str, func, *args, **kwargs):
        try:
            path = func(*args, **kwargs)
            if path:
                generated.append({
                    "name": name,
                    "group": group,
                    "path": path,
                    "filename": Path(path).name,
                })
        except Exception as exc:
            logger.warning("Chart '%s' failed: %s", name, exc)

    # ── Dataset Overview ──────────────────────────────────────────────────────
    try_add("Missing Values Bar",      "Dataset Overview", chart_missing_values_bar,      df, charts_dir / "missing_bar.png")
    try_add("Missing Values Heatmap",  "Dataset Overview", chart_missing_heatmap,         df, charts_dir / "missing_heatmap.png")
    try_add("Data Type Distribution",  "Dataset Overview", chart_dtype_distribution,      df, charts_dir / "dtype_dist.png")
    try_add("Numerical Histograms",    "Dataset Overview", chart_numerical_histograms,    df, charts_dir / "histograms.png")
    try_add("Feature Boxplots",        "Dataset Overview", chart_boxplots,                df, charts_dir / "boxplots.png")
    try_add("Correlation Heatmap",     "Dataset Overview", chart_correlation_heatmap,     df, charts_dir / "correlation.png")
    try_add("Feature Distributions",  "Dataset Overview", chart_feature_distribution_grid, df, target_col, charts_dir / "distributions.png")
    if target_col:
        try_add("Class Distribution",  "Dataset Overview", chart_class_distribution,      df, target_col, charts_dir / "class_dist.png")

    # ── Model Comparison ─────────────────────────────────────────────────────
    if len(models_data) >= 2:
        try_add("Model Metrics Comparison",     "Model Comparison", chart_model_comparison,           models_data, task_type, charts_dir / "model_comparison.png")
        try_add("Training Time Comparison",     "Model Comparison", chart_training_time_comparison,   models_data, charts_dir / "time_comparison.png")

    # ── Per best-model charts ────────────────────────────────────────────────
    if best_model_data and npz_path:
        try:
            npz = np.load(npz_path, allow_pickle=True)
            X_test = npz["X_test"]
            y_test = npz["y_test"]
            model_path = best_model_data.get("model_path")
            model_name = best_model_data.get("model_name", "Best Model")

            if model_path and Path(model_path).exists():
                estimator = joblib.load(model_path)
                y_pred = estimator.predict(X_test)

                if task_type == "regression":
                    try_add("Actual vs Predicted",  "Model Performance", chart_actual_vs_predicted, y_test, y_pred, model_name, charts_dir / "actual_vs_predicted.png")
                    try_add("Residual Analysis",    "Model Performance", chart_residuals,            y_test, y_pred, model_name, charts_dir / "residuals.png")
                    try_add("Prediction Error",     "Model Performance", chart_prediction_error,     y_test, y_pred, model_name, charts_dir / "prediction_error.png")

                elif task_type == "classification":
                    classes = [str(c) for c in sorted(np.unique(y_test))]
                    try_add("Confusion Matrix",     "Model Performance", chart_confusion_matrix,   y_test, y_pred, classes, model_name, charts_dir / "confusion_matrix.png")
                    try_add("Class-wise Accuracy",  "Model Performance", chart_classwise_accuracy, y_test, y_pred, classes, model_name, charts_dir / "classwise_accuracy.png")
                    if hasattr(estimator, "predict_proba"):
                        y_prob = estimator.predict_proba(X_test)
                        try_add("ROC Curve",            "Model Performance", chart_roc_curve,          y_test, y_prob, classes, model_name, charts_dir / "roc_curve.png")
                        if len(classes) == 2:
                            try_add("Precision-Recall Curve", "Model Performance", chart_precision_recall, y_test, y_prob, model_name, charts_dir / "precision_recall.png")

        except Exception as exc:
            logger.error("Best-model charts failed: %s", exc)

    # ── Feature Importance ────────────────────────────────────────────────────
    if best_model_data:
        fi = best_model_data.get("feature_importance")
        model_name = best_model_data.get("model_name", "Best Model")
        if fi and isinstance(fi, dict):
            try_add("Feature Importance Bar", "Feature Importance", chart_feature_importance_bar, fi, model_name, charts_dir / "feature_importance.png")

    # ── SHAP Charts ───────────────────────────────────────────────────────────
    if shap_data and best_model_data:
        model_name = best_model_data.get("model_name", "Best Model")
        fi_names = list(shap_data.get("feature_importance", {}).keys())
        try_add("SHAP Summary Plot",    "SHAP Analysis", chart_shap_summary, shap_data, fi_names, model_name, charts_dir / "shap_summary.png")
        try_add("SHAP Bar Plot",        "SHAP Analysis", chart_shap_bar,     shap_data, model_name, charts_dir / "shap_bar.png")

    logger.info("Generated %d charts for session %s", len(generated), session_id)
    return generated
