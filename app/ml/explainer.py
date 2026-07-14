"""
SHAP-based model explainability.
Supports TreeExplainer, LinearExplainer, and KernelExplainer (fallback).
Returns summary values, feature importance, and dependence data.
"""
import warnings
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import shap

warnings.filterwarnings("ignore")


TREE_MODELS = {
    "RandomForestClassifier", "RandomForestRegressor",
    "ExtraTreesClassifier", "ExtraTreesRegressor",
    "GradientBoostingClassifier", "GradientBoostingRegressor",
    "DecisionTreeClassifier", "DecisionTreeRegressor",
    "XGBClassifier", "XGBRegressor",
    "LGBMClassifier", "LGBMRegressor",
    "CatBoostClassifier", "CatBoostRegressor",
    "AdaBoostClassifier", "AdaBoostRegressor",
}

LINEAR_MODELS = {
    "LogisticRegression", "LinearRegression", "Ridge", "Lasso",
    "LinearDiscriminantAnalysis",
}


def explain_model(
    estimator: Any,
    model_class: str,
    X_train: np.ndarray,
    X_test: np.ndarray,
    feature_names: List[str],
    task_type: str,
    max_samples: int = 200,
) -> Dict[str, Any]:
    """
    Compute SHAP values and return explainability data.
    """
    # Limit samples for performance
    n_background = min(100, len(X_train))
    n_explain = min(max_samples, len(X_test))

    background = X_train[:n_background]
    explain_data = X_test[:n_explain]

    shap_values = None
    explainer_type = "kernel"

    try:
        if model_class in TREE_MODELS:
            explainer = shap.TreeExplainer(estimator, background)
            explainer_type = "tree"
            sv = explainer.shap_values(explain_data, check_additivity=False)
            # For multiclass, take the first class or mean
            if isinstance(sv, list):
                shap_values = np.array(sv).mean(axis=0) if len(sv) > 2 else sv[1]
            else:
                shap_values = sv

        elif model_class in LINEAR_MODELS:
            explainer = shap.LinearExplainer(estimator, background)
            explainer_type = "linear"
            sv = explainer.shap_values(explain_data)
            if isinstance(sv, list):
                shap_values = np.array(sv).mean(axis=0)
            else:
                shap_values = sv

        else:
            # KernelExplainer (slower, universal)
            if task_type == "classification" and hasattr(estimator, "predict_proba"):
                predict_fn = estimator.predict_proba
            else:
                predict_fn = estimator.predict

            explainer = shap.KernelExplainer(predict_fn, background[:50])
            explainer_type = "kernel"
            sv = explainer.shap_values(explain_data[:50], silent=True)
            if isinstance(sv, list):
                shap_values = np.array(sv).mean(axis=0)
            else:
                shap_values = sv

        if shap_values is None:
            raise ValueError("SHAP values are None")

        # Ensure 2D
        if shap_values.ndim == 1:
            shap_values = shap_values.reshape(1, -1)

        # Mean absolute SHAP per feature
        mean_abs_shap = np.abs(shap_values).mean(axis=0)

        # Feature importance ranking
        importance_dict = {
            feature_names[i]: float(mean_abs_shap[i])
            for i in range(min(len(feature_names), len(mean_abs_shap)))
        }
        sorted_features = sorted(importance_dict.items(), key=lambda x: x[1], reverse=True)

        # SHAP summary data (top 20 features)
        top_n = min(20, len(sorted_features))
        top_features = [f[0] for f in sorted_features[:top_n]]
        top_indices = [feature_names.index(f) for f in top_features if f in feature_names]

        shap_summary = {}
        for idx in top_indices[:top_n]:
            if idx >= shap_values.shape[1]:
                continue
            feat_name = feature_names[idx]
            vals = shap_values[:, idx].tolist()
            feat_vals = explain_data[:, idx].tolist() if len(explain_data) > 0 else []
            shap_summary[feat_name] = {
                "shap_values": vals,
                "feature_values": feat_vals,
                "mean_abs": float(mean_abs_shap[idx]),
            }

        return {
            "explainer_type": explainer_type,
            "feature_importance": importance_dict,
            "top_features": top_features,
            "shap_summary": shap_summary,
            "n_samples_explained": n_explain,
        }

    except Exception as e:
        # Fallback: use feature importances if available
        importance_dict = {}
        if hasattr(estimator, "feature_importances_"):
            fi = estimator.feature_importances_
            importance_dict = {
                feature_names[i]: float(fi[i])
                for i in range(min(len(feature_names), len(fi)))
            }
        elif hasattr(estimator, "coef_"):
            coef = estimator.coef_
            if coef.ndim > 1:
                coef = np.abs(coef).mean(axis=0)
            importance_dict = {
                feature_names[i]: float(abs(coef[i]))
                for i in range(min(len(feature_names), len(coef)))
            }

        sorted_features = sorted(importance_dict.items(), key=lambda x: x[1], reverse=True)
        top_features = [f[0] for f in sorted_features[:20]]

        return {
            "explainer_type": "fallback",
            "feature_importance": importance_dict,
            "top_features": top_features,
            "shap_summary": {},
            "n_samples_explained": 0,
            "error": str(e),
        }
