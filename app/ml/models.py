"""
All ML model definitions and training logic.
Supports: Classification, Regression, Clustering
"""
import time
import warnings
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional, Tuple

import numpy as np
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.ensemble import (
    AdaBoostClassifier, AdaBoostRegressor,
    ExtraTreesClassifier, ExtraTreesRegressor,
    GradientBoostingClassifier, GradientBoostingRegressor,
    RandomForestClassifier, RandomForestRegressor,
)
from sklearn.linear_model import (
    Lasso, LinearRegression, LogisticRegression, Ridge
)
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier, KNeighborsRegressor
from sklearn.neural_network import MLPClassifier, MLPRegressor
from sklearn.svm import SVC, SVR
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor
from sklearn.cluster import KMeans, DBSCAN, AgglomerativeClustering
from sklearn.ensemble import IsolationForest

import xgboost as xgb
import lightgbm as lgb
import catboost as cb

from app.core.config import settings

warnings.filterwarnings("ignore")


@dataclass
class ModelDefinition:
    name: str
    display_name: str
    model_class: str
    estimator: Any
    task_types: List[str]  # classification, regression, clustering
    default_params: Dict[str, Any] = field(default_factory=dict)
    supports_feature_importance: bool = True
    supports_predict_proba: bool = False


def get_all_models(task_type: str) -> List[ModelDefinition]:
    """Return list of ModelDefinitions for a given task type."""
    rs = settings.RANDOM_STATE

    if task_type == "classification":
        return [
            ModelDefinition(
                name="logistic_regression",
                display_name="Logistic Regression",
                model_class="LogisticRegression",
                estimator=LogisticRegression(
                    random_state=rs, max_iter=1000, C=1.0, solver="lbfgs", multi_class="auto"
                ),
                task_types=["classification"],
                supports_predict_proba=True,
                supports_feature_importance=False,
            ),
            ModelDefinition(
                name="decision_tree",
                display_name="Decision Tree",
                model_class="DecisionTreeClassifier",
                estimator=DecisionTreeClassifier(random_state=rs, max_depth=10),
                task_types=["classification"],
                supports_predict_proba=True,
            ),
            ModelDefinition(
                name="random_forest",
                display_name="Random Forest",
                model_class="RandomForestClassifier",
                estimator=RandomForestClassifier(
                    n_estimators=100, random_state=rs, n_jobs=-1
                ),
                task_types=["classification"],
                supports_predict_proba=True,
            ),
            ModelDefinition(
                name="extra_trees",
                display_name="Extra Trees",
                model_class="ExtraTreesClassifier",
                estimator=ExtraTreesClassifier(
                    n_estimators=100, random_state=rs, n_jobs=-1
                ),
                task_types=["classification"],
                supports_predict_proba=True,
            ),
            ModelDefinition(
                name="gradient_boosting",
                display_name="Gradient Boosting",
                model_class="GradientBoostingClassifier",
                estimator=GradientBoostingClassifier(
                    n_estimators=100, random_state=rs, max_depth=5
                ),
                task_types=["classification"],
                supports_predict_proba=True,
            ),
            ModelDefinition(
                name="adaboost",
                display_name="AdaBoost",
                model_class="AdaBoostClassifier",
                estimator=AdaBoostClassifier(n_estimators=100, random_state=rs, algorithm="SAMME"),
                task_types=["classification"],
                supports_predict_proba=True,
                supports_feature_importance=False,
            ),
            ModelDefinition(
                name="xgboost",
                display_name="XGBoost",
                model_class="XGBClassifier",
                estimator=xgb.XGBClassifier(
                    n_estimators=100, random_state=rs,
                    use_label_encoder=False, eval_metric="logloss",
                    verbosity=0, n_jobs=-1,
                ),
                task_types=["classification"],
                supports_predict_proba=True,
            ),
            ModelDefinition(
                name="lightgbm",
                display_name="LightGBM",
                model_class="LGBMClassifier",
                estimator=lgb.LGBMClassifier(
                    n_estimators=100, random_state=rs,
                    verbose=-1, n_jobs=-1,
                ),
                task_types=["classification"],
                supports_predict_proba=True,
            ),
            ModelDefinition(
                name="catboost",
                display_name="CatBoost",
                model_class="CatBoostClassifier",
                estimator=cb.CatBoostClassifier(
                    iterations=100, random_seed=rs,
                    verbose=0, thread_count=-1,
                ),
                task_types=["classification"],
                supports_predict_proba=True,
            ),
            ModelDefinition(
                name="knn",
                display_name="K-Nearest Neighbors",
                model_class="KNeighborsClassifier",
                estimator=KNeighborsClassifier(n_neighbors=5, n_jobs=-1),
                task_types=["classification"],
                supports_predict_proba=True,
                supports_feature_importance=False,
            ),
            ModelDefinition(
                name="naive_bayes",
                display_name="Naive Bayes",
                model_class="GaussianNB",
                estimator=GaussianNB(),
                task_types=["classification"],
                supports_predict_proba=True,
                supports_feature_importance=False,
            ),
            ModelDefinition(
                name="svm",
                display_name="Support Vector Machine",
                model_class="SVC",
                estimator=SVC(
                    kernel="rbf", probability=True, random_state=rs, max_iter=1000
                ),
                task_types=["classification"],
                supports_predict_proba=True,
                supports_feature_importance=False,
            ),
            ModelDefinition(
                name="mlp",
                display_name="Neural Network (MLP)",
                model_class="MLPClassifier",
                estimator=MLPClassifier(
                    hidden_layer_sizes=(100, 50),
                    max_iter=300,
                    random_state=rs,
                ),
                task_types=["classification"],
                supports_predict_proba=True,
                supports_feature_importance=False,
            ),
        ]

    elif task_type == "regression":
        return [
            ModelDefinition(
                name="linear_regression",
                display_name="Linear Regression",
                model_class="LinearRegression",
                estimator=LinearRegression(n_jobs=-1),
                task_types=["regression"],
                supports_feature_importance=False,
            ),
            ModelDefinition(
                name="ridge",
                display_name="Ridge Regression",
                model_class="Ridge",
                estimator=Ridge(alpha=1.0, random_state=rs),
                task_types=["regression"],
                supports_feature_importance=False,
            ),
            ModelDefinition(
                name="lasso",
                display_name="Lasso Regression",
                model_class="Lasso",
                estimator=Lasso(alpha=0.01, random_state=rs, max_iter=2000),
                task_types=["regression"],
                supports_feature_importance=False,
            ),
            ModelDefinition(
                name="decision_tree",
                display_name="Decision Tree",
                model_class="DecisionTreeRegressor",
                estimator=DecisionTreeRegressor(random_state=rs, max_depth=10),
                task_types=["regression"],
            ),
            ModelDefinition(
                name="random_forest",
                display_name="Random Forest",
                model_class="RandomForestRegressor",
                estimator=RandomForestRegressor(n_estimators=100, random_state=rs, n_jobs=-1),
                task_types=["regression"],
            ),
            ModelDefinition(
                name="extra_trees",
                display_name="Extra Trees",
                model_class="ExtraTreesRegressor",
                estimator=ExtraTreesRegressor(n_estimators=100, random_state=rs, n_jobs=-1),
                task_types=["regression"],
            ),
            ModelDefinition(
                name="gradient_boosting",
                display_name="Gradient Boosting",
                model_class="GradientBoostingRegressor",
                estimator=GradientBoostingRegressor(n_estimators=100, random_state=rs),
                task_types=["regression"],
            ),
            ModelDefinition(
                name="adaboost",
                display_name="AdaBoost",
                model_class="AdaBoostRegressor",
                estimator=AdaBoostRegressor(n_estimators=100, random_state=rs),
                task_types=["regression"],
                supports_feature_importance=False,
            ),
            ModelDefinition(
                name="xgboost",
                display_name="XGBoost",
                model_class="XGBRegressor",
                estimator=xgb.XGBRegressor(
                    n_estimators=100, random_state=rs, verbosity=0, n_jobs=-1
                ),
                task_types=["regression"],
            ),
            ModelDefinition(
                name="lightgbm",
                display_name="LightGBM",
                model_class="LGBMRegressor",
                estimator=lgb.LGBMRegressor(
                    n_estimators=100, random_state=rs, verbose=-1, n_jobs=-1
                ),
                task_types=["regression"],
            ),
            ModelDefinition(
                name="catboost",
                display_name="CatBoost",
                model_class="CatBoostRegressor",
                estimator=cb.CatBoostRegressor(
                    iterations=100, random_seed=rs, verbose=0, thread_count=-1
                ),
                task_types=["regression"],
            ),
            ModelDefinition(
                name="knn",
                display_name="K-Nearest Neighbors",
                model_class="KNeighborsRegressor",
                estimator=KNeighborsRegressor(n_neighbors=5, n_jobs=-1),
                task_types=["regression"],
                supports_feature_importance=False,
            ),
            ModelDefinition(
                name="svr",
                display_name="Support Vector Regressor",
                model_class="SVR",
                estimator=SVR(kernel="rbf", max_iter=1000),
                task_types=["regression"],
                supports_feature_importance=False,
            ),
            ModelDefinition(
                name="mlp",
                display_name="Neural Network (MLP)",
                model_class="MLPRegressor",
                estimator=MLPRegressor(
                    hidden_layer_sizes=(100, 50),
                    max_iter=300,
                    random_state=rs,
                ),
                task_types=["regression"],
                supports_feature_importance=False,
            ),
        ]

    elif task_type == "clustering":
        return [
            ModelDefinition(
                name="kmeans",
                display_name="K-Means",
                model_class="KMeans",
                estimator=KMeans(n_clusters=3, random_state=rs, n_init=10),
                task_types=["clustering"],
                supports_feature_importance=False,
            ),
            ModelDefinition(
                name="dbscan",
                display_name="DBSCAN",
                model_class="DBSCAN",
                estimator=DBSCAN(eps=0.5, min_samples=5),
                task_types=["clustering"],
                supports_feature_importance=False,
            ),
            ModelDefinition(
                name="agglomerative",
                display_name="Agglomerative Clustering",
                model_class="AgglomerativeClustering",
                estimator=AgglomerativeClustering(n_clusters=3),
                task_types=["clustering"],
                supports_feature_importance=False,
            ),
        ]

    return []


def train_model(
    model_def: ModelDefinition,
    X_train: np.ndarray,
    y_train: Optional[np.ndarray],
    X_test: np.ndarray,
) -> Dict[str, Any]:
    """Train a single model and return results."""
    estimator = model_def.estimator

    start_time = time.time()
    if model_def.task_types[0] == "clustering":
        estimator.fit(X_train)
        y_pred_train = estimator.labels_ if hasattr(estimator, "labels_") else estimator.predict(X_train)
    else:
        estimator.fit(X_train, y_train)
    training_time = time.time() - start_time

    # Prediction timing
    pred_start = time.time()
    if model_def.task_types[0] == "clustering":
        y_pred = estimator.labels_ if hasattr(estimator, "labels_") else estimator.predict(X_train)
        y_prob = None
    else:
        y_pred = estimator.predict(X_test)
        y_prob = None
        if model_def.supports_predict_proba and hasattr(estimator, "predict_proba"):
            try:
                y_prob = estimator.predict_proba(X_test)
            except Exception:
                y_prob = None
    pred_time_ms = (time.time() - pred_start) * 1000

    # Feature importance
    feature_importance = None
    if model_def.supports_feature_importance:
        if hasattr(estimator, "feature_importances_"):
            feature_importance = estimator.feature_importances_.tolist()
        elif hasattr(estimator, "coef_"):
            coef = estimator.coef_
            if coef.ndim > 1:
                coef = np.abs(coef).mean(axis=0)
            feature_importance = np.abs(coef).tolist()

    return {
        "estimator": estimator,
        "y_pred": y_pred,
        "y_prob": y_prob,
        "training_time_seconds": training_time,
        "prediction_time_ms": pred_time_ms,
        "feature_importance": feature_importance,
        "params": estimator.get_params() if hasattr(estimator, "get_params") else {},
    }
