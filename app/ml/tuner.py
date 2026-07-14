"""
Optuna-based hyperparameter tuning for all models.
Auto-detects model type and builds appropriate search space.
"""
import warnings
from typing import Any, Callable, Dict, Optional, Tuple

import numpy as np
import optuna
from optuna.samplers import TPESampler
from sklearn.model_selection import cross_val_score

from app.core.config import settings

warnings.filterwarnings("ignore")
optuna.logging.set_verbosity(optuna.logging.WARNING)


# ─── Search Spaces ─────────────────────────────────────────────────────────────
def get_search_space(model_class: str, trial: optuna.Trial) -> Dict[str, Any]:
    """Return hyperparameter suggestions for a given model class."""
    spaces = {
        "LogisticRegression": lambda t: {
            "C": t.suggest_float("C", 0.001, 100.0, log=True),
            "max_iter": t.suggest_int("max_iter", 200, 2000, step=200),
            "solver": t.suggest_categorical("solver", ["lbfgs", "saga"]),
        },
        "DecisionTreeClassifier": lambda t: {
            "max_depth": t.suggest_int("max_depth", 2, 30),
            "min_samples_split": t.suggest_int("min_samples_split", 2, 20),
            "min_samples_leaf": t.suggest_int("min_samples_leaf", 1, 10),
            "criterion": t.suggest_categorical("criterion", ["gini", "entropy"]),
        },
        "DecisionTreeRegressor": lambda t: {
            "max_depth": t.suggest_int("max_depth", 2, 30),
            "min_samples_split": t.suggest_int("min_samples_split", 2, 20),
            "min_samples_leaf": t.suggest_int("min_samples_leaf", 1, 10),
        },
        "RandomForestClassifier": lambda t: {
            "n_estimators": t.suggest_int("n_estimators", 50, 300, step=50),
            "max_depth": t.suggest_int("max_depth", 3, 20),
            "min_samples_split": t.suggest_int("min_samples_split", 2, 10),
            "min_samples_leaf": t.suggest_int("min_samples_leaf", 1, 5),
            "max_features": t.suggest_categorical("max_features", ["sqrt", "log2", 0.5]),
        },
        "RandomForestRegressor": lambda t: {
            "n_estimators": t.suggest_int("n_estimators", 50, 300, step=50),
            "max_depth": t.suggest_int("max_depth", 3, 20),
            "min_samples_split": t.suggest_int("min_samples_split", 2, 10),
            "min_samples_leaf": t.suggest_int("min_samples_leaf", 1, 5),
        },
        "ExtraTreesClassifier": lambda t: {
            "n_estimators": t.suggest_int("n_estimators", 50, 300, step=50),
            "max_depth": t.suggest_int("max_depth", 3, 20),
            "min_samples_split": t.suggest_int("min_samples_split", 2, 10),
        },
        "ExtraTreesRegressor": lambda t: {
            "n_estimators": t.suggest_int("n_estimators", 50, 300, step=50),
            "max_depth": t.suggest_int("max_depth", 3, 20),
        },
        "GradientBoostingClassifier": lambda t: {
            "n_estimators": t.suggest_int("n_estimators", 50, 300, step=50),
            "learning_rate": t.suggest_float("learning_rate", 0.01, 0.3, log=True),
            "max_depth": t.suggest_int("max_depth", 2, 8),
            "subsample": t.suggest_float("subsample", 0.6, 1.0),
        },
        "GradientBoostingRegressor": lambda t: {
            "n_estimators": t.suggest_int("n_estimators", 50, 300, step=50),
            "learning_rate": t.suggest_float("learning_rate", 0.01, 0.3, log=True),
            "max_depth": t.suggest_int("max_depth", 2, 8),
            "subsample": t.suggest_float("subsample", 0.6, 1.0),
        },
        "XGBClassifier": lambda t: {
            "n_estimators": t.suggest_int("n_estimators", 50, 300, step=50),
            "learning_rate": t.suggest_float("learning_rate", 0.01, 0.3, log=True),
            "max_depth": t.suggest_int("max_depth", 2, 10),
            "subsample": t.suggest_float("subsample", 0.6, 1.0),
            "colsample_bytree": t.suggest_float("colsample_bytree", 0.6, 1.0),
            "reg_alpha": t.suggest_float("reg_alpha", 1e-8, 1.0, log=True),
            "reg_lambda": t.suggest_float("reg_lambda", 1e-8, 1.0, log=True),
        },
        "XGBRegressor": lambda t: {
            "n_estimators": t.suggest_int("n_estimators", 50, 300, step=50),
            "learning_rate": t.suggest_float("learning_rate", 0.01, 0.3, log=True),
            "max_depth": t.suggest_int("max_depth", 2, 10),
            "subsample": t.suggest_float("subsample", 0.6, 1.0),
            "colsample_bytree": t.suggest_float("colsample_bytree", 0.6, 1.0),
        },
        "LGBMClassifier": lambda t: {
            "n_estimators": t.suggest_int("n_estimators", 50, 300, step=50),
            "learning_rate": t.suggest_float("learning_rate", 0.01, 0.3, log=True),
            "max_depth": t.suggest_int("max_depth", 2, 12),
            "num_leaves": t.suggest_int("num_leaves", 10, 150),
            "subsample": t.suggest_float("subsample", 0.6, 1.0),
            "colsample_bytree": t.suggest_float("colsample_bytree", 0.6, 1.0),
        },
        "LGBMRegressor": lambda t: {
            "n_estimators": t.suggest_int("n_estimators", 50, 300, step=50),
            "learning_rate": t.suggest_float("learning_rate", 0.01, 0.3, log=True),
            "max_depth": t.suggest_int("max_depth", 2, 12),
            "num_leaves": t.suggest_int("num_leaves", 10, 150),
        },
        "CatBoostClassifier": lambda t: {
            "iterations": t.suggest_int("iterations", 50, 300, step=50),
            "learning_rate": t.suggest_float("learning_rate", 0.01, 0.3, log=True),
            "depth": t.suggest_int("depth", 2, 10),
            "l2_leaf_reg": t.suggest_float("l2_leaf_reg", 1e-3, 10.0, log=True),
        },
        "CatBoostRegressor": lambda t: {
            "iterations": t.suggest_int("iterations", 50, 300, step=50),
            "learning_rate": t.suggest_float("learning_rate", 0.01, 0.3, log=True),
            "depth": t.suggest_int("depth", 2, 10),
        },
        "Ridge": lambda t: {
            "alpha": t.suggest_float("alpha", 0.001, 100.0, log=True),
        },
        "Lasso": lambda t: {
            "alpha": t.suggest_float("alpha", 0.001, 10.0, log=True),
            "max_iter": t.suggest_int("max_iter", 500, 5000, step=500),
        },
        "SVC": lambda t: {
            "C": t.suggest_float("C", 0.001, 100.0, log=True),
            "gamma": t.suggest_categorical("gamma", ["scale", "auto"]),
            "kernel": t.suggest_categorical("kernel", ["rbf", "sigmoid"]),
        },
        "SVR": lambda t: {
            "C": t.suggest_float("C", 0.001, 100.0, log=True),
            "epsilon": t.suggest_float("epsilon", 0.01, 1.0),
            "gamma": t.suggest_categorical("gamma", ["scale", "auto"]),
        },
        "KNeighborsClassifier": lambda t: {
            "n_neighbors": t.suggest_int("n_neighbors", 2, 20),
            "weights": t.suggest_categorical("weights", ["uniform", "distance"]),
            "metric": t.suggest_categorical("metric", ["euclidean", "manhattan"]),
        },
        "KNeighborsRegressor": lambda t: {
            "n_neighbors": t.suggest_int("n_neighbors", 2, 20),
            "weights": t.suggest_categorical("weights", ["uniform", "distance"]),
        },
        "MLPClassifier": lambda t: {
            "hidden_layer_sizes": t.suggest_categorical(
                "hidden_layer_sizes",
                [(50,), (100,), (100, 50), (200, 100), (100, 50, 25)],
            ),
            "learning_rate_init": t.suggest_float("learning_rate_init", 1e-4, 1e-2, log=True),
            "alpha": t.suggest_float("alpha", 1e-5, 1e-2, log=True),
            "max_iter": t.suggest_int("max_iter", 100, 500, step=100),
        },
        "MLPRegressor": lambda t: {
            "hidden_layer_sizes": t.suggest_categorical(
                "hidden_layer_sizes",
                [(50,), (100,), (100, 50), (200, 100)],
            ),
            "learning_rate_init": t.suggest_float("learning_rate_init", 1e-4, 1e-2, log=True),
            "alpha": t.suggest_float("alpha", 1e-5, 1e-2, log=True),
            "max_iter": t.suggest_int("max_iter", 100, 500, step=100),
        },
    }
    builder = spaces.get(model_class)
    if builder:
        return builder(trial)
    return {}


def tune_model(
    estimator_class: type,
    model_class_name: str,
    X_train: np.ndarray,
    y_train: np.ndarray,
    task_type: str,
    n_trials: int = 30,
    timeout: int = 300,
    progress_callback: Optional[Callable] = None,
) -> Tuple[Dict[str, Any], float, int]:
    """
    Run Optuna HPO. Returns (best_params, best_score, n_completed_trials).
    """
    scoring = "accuracy" if task_type == "classification" else "r2"
    direction = "maximize"

    def objective(trial: optuna.Trial) -> float:
        params = get_search_space(model_class_name, trial)
        if not params:
            return 0.0

        # Create fresh estimator with trial params
        try:
            est = estimator_class(**params)
            # Silence verbose
            if hasattr(est, "verbose"):
                est.verbose = 0
            if hasattr(est, "verbosity"):
                est.verbosity = 0

            scores = cross_val_score(
                est, X_train, y_train,
                cv=3,
                scoring=scoring,
                n_jobs=-1,
            )
            score = float(scores.mean())
        except Exception:
            score = -999.0

        if progress_callback:
            progress_callback(trial.number + 1, n_trials)

        return score

    sampler = TPESampler(seed=settings.RANDOM_STATE)
    study = optuna.create_study(direction=direction, sampler=sampler)
    study.optimize(
        objective,
        n_trials=n_trials,
        timeout=timeout,
        show_progress_bar=False,
    )

    return study.best_params, study.best_value, len(study.trials)
