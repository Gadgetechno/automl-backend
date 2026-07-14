"""
Full Data Cleaning Pipeline:
- Remove duplicates
- Handle missing values (smart strategy)
- Outlier detection + handling
- Categorical encoding
- Feature scaling
- Feature selection
Returns cleaned X_train, X_test, y_train, y_test + preprocessing pipeline
"""
import warnings
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import IsolationForest
from sklearn.feature_selection import SelectFromModel, VarianceThreshold
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import (
    LabelEncoder, MinMaxScaler, OneHotEncoder,
    RobustScaler, StandardScaler, OrdinalEncoder
)
from sklearn.model_selection import train_test_split

from app.core.config import settings
from app.schemas.dataset import CleaningConfig

warnings.filterwarnings("ignore")


class DataCleaner:
    """Full ML data cleaning and preprocessing pipeline."""

    def __init__(self, config: CleaningConfig):
        self.config = config
        self.report: Dict[str, Any] = {
            "transformations": [],
            "missing_filled": {},
            "outliers_handled": {},
            "columns_encoded": [],
            "columns_dropped": [],
            "duplicates_removed": 0,
            "rows_removed": 0,
        }
        self.label_encoder: Optional[LabelEncoder] = None
        self.preprocessing_pipeline: Optional[Pipeline] = None
        self.feature_names: List[str] = []
        self.target_encoder: Optional[LabelEncoder] = None

    def fit_transform(
        self, df: pd.DataFrame
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, List[str]]:
        """
        Run full cleaning pipeline.
        Returns: X_train, X_test, y_train, y_test, feature_names
        """
        original_shape = df.shape
        df = df.copy()

        # 1. Drop ID-like columns
        df = self._drop_id_columns(df)

        # 2. Remove duplicates
        if self.config.remove_duplicates:
            n_before = len(df)
            df = df.drop_duplicates()
            removed = n_before - len(df)
            self.report["duplicates_removed"] = removed
            if removed > 0:
                self.report["transformations"].append(f"Removed {removed} duplicate rows")

        # 3. Separate target
        target_col = self.config.target_column
        if target_col not in df.columns:
            raise ValueError(f"Target column '{target_col}' not found in dataset")

        y = df[target_col].copy()
        X = df.drop(columns=[target_col])

        # 4. Drop datetime columns for now (not yet supported)
        datetime_cols = X.select_dtypes(include=["datetime64"]).columns.tolist()
        if datetime_cols:
            X = X.drop(columns=datetime_cols)
            self.report["columns_dropped"].extend(datetime_cols)

        # 5. Handle missing in target
        y_null_mask = y.isna()
        if y_null_mask.sum() > 0:
            X = X[~y_null_mask]
            y = y[~y_null_mask]
            self.report["rows_removed"] += y_null_mask.sum()
            self.report["transformations"].append(
                f"Dropped {y_null_mask.sum()} rows with missing target"
            )

        # 6. Encode target for classification
        if self.config.task_type == "classification":
            self.target_encoder = LabelEncoder()
            y = pd.Series(self.target_encoder.fit_transform(y.astype(str)))

        # 7. Identify column types
        numeric_cols = X.select_dtypes(include=[np.number]).columns.tolist()
        categorical_cols = X.select_dtypes(include=["object", "category"]).columns.tolist()

        # Filter high-cardinality categorical cols
        high_card_cols = [
            c for c in categorical_cols
            if X[c].nunique() > 50
        ]
        categorical_cols = [c for c in categorical_cols if c not in high_card_cols]
        if high_card_cols:
            X = X.drop(columns=high_card_cols)
            self.report["columns_dropped"].extend(high_card_cols)
            self.report["transformations"].append(
                f"Dropped {len(high_card_cols)} high-cardinality text columns"
            )

        # 8. Handle outliers in numeric columns (before imputation)
        if self.config.handle_outliers != "none" and len(numeric_cols) > 0:
            X = self._handle_outliers(X, numeric_cols)

        # 9. Build preprocessing pipeline
        transformers = []

        # Numeric pipeline
        if numeric_cols:
            numeric_steps = [
                ("imputer", self._get_numeric_imputer()),
                ("scaler", self._get_scaler()),
            ]
            transformers.append(("numeric", Pipeline(numeric_steps), numeric_cols))

        # Categorical pipeline
        if categorical_cols:
            cat_steps = [
                ("imputer", SimpleImputer(strategy="most_frequent")),
                ("encoder", self._get_encoder(categorical_cols, X, y)),
            ]
            transformers.append(("categorical", Pipeline(cat_steps), categorical_cols))
            self.report["columns_encoded"] = categorical_cols

        if not transformers:
            raise ValueError("No features remaining after cleaning")

        preprocessor = ColumnTransformer(transformers=transformers, remainder="drop")

        # 10. Train/test split
        X_train, X_test, y_train, y_test = train_test_split(
            X, y,
            test_size=self.config.test_size,
            random_state=settings.RANDOM_STATE,
            stratify=y if self.config.task_type == "classification" and len(y.unique()) > 1 else None,
        )

        # 11. Fit and transform
        X_train_transformed = preprocessor.fit_transform(X_train)
        X_test_transformed = preprocessor.transform(X_test)

        # 12. Get feature names
        self.feature_names = self._get_feature_names(
            preprocessor, numeric_cols, categorical_cols
        )
        self.preprocessing_pipeline = preprocessor

        # Update report
        self.report["original_shape"] = list(original_shape)
        self.report["final_shape"] = list(X_train_transformed.shape)
        self.report["feature_names"] = self.feature_names
        self.report["transformations"].append(
            f"Split: {len(X_train)} train / {len(X_test)} test rows"
        )

        return (
            X_train_transformed, X_test_transformed,
            y_train.values, y_test.values,
            self.feature_names,
        )

    def _drop_id_columns(self, df: pd.DataFrame) -> pd.DataFrame:
        """Drop columns that look like IDs."""
        id_cols = []
        for col in df.columns:
            col_lower = col.lower()
            if (
                any(x in col_lower for x in ["_id", "uuid", "index"])
                and df[col].nunique() == len(df)
                and col != self.config.target_column
            ):
                id_cols.append(col)
        if id_cols:
            df = df.drop(columns=id_cols)
            self.report["columns_dropped"].extend(id_cols)
        return df

    def _handle_outliers(self, X: pd.DataFrame, numeric_cols: list) -> pd.DataFrame:
        """Handle outliers via clipping (IQR) or winsorization."""
        method = self.config.handle_outliers
        handled = {}

        for col in numeric_cols:
            if col not in X.columns:
                continue
            series = X[col].dropna()
            if len(series) == 0:
                continue

            Q1 = series.quantile(0.25)
            Q3 = series.quantile(0.75)
            IQR = Q3 - Q1
            lower = Q1 - 1.5 * IQR
            upper = Q3 + 1.5 * IQR

            outlier_mask = (X[col] < lower) | (X[col] > upper)
            n_outliers = outlier_mask.sum()

            if n_outliers == 0:
                continue

            if method == "clip":
                X[col] = X[col].clip(lower=lower, upper=upper)
                handled[col] = int(n_outliers)
            elif method == "winsorize":
                X[col] = stats.mstats.winsorize(X[col].fillna(X[col].median()), limits=[0.05, 0.05])
                handled[col] = int(n_outliers)
            elif method == "remove":
                X = X[~outlier_mask]
                self.report["rows_removed"] += int(n_outliers)

        self.report["outliers_handled"] = handled
        if handled:
            self.report["transformations"].append(
                f"Handled outliers in {len(handled)} columns using {method}"
            )
        return X

    def _get_numeric_imputer(self) -> SimpleImputer:
        strategy_map = {
            "mean": "mean",
            "median": "median",
            "mode": "most_frequent",
            "auto": "median",
            "drop": "median",
        }
        strategy = strategy_map.get(self.config.handle_missing, "median")
        return SimpleImputer(strategy=strategy)

    def _get_scaler(self):
        if not self.config.scale_features:
            from sklearn.preprocessing import FunctionTransformer
            return FunctionTransformer()
        scalers = {
            "standard": StandardScaler(),
            "minmax": MinMaxScaler(),
            "robust": RobustScaler(),
        }
        return scalers.get(self.config.scaling_method, StandardScaler())

    def _get_encoder(self, cat_cols: list, X: pd.DataFrame, y: pd.Series):
        max_cats = max((X[c].nunique() for c in cat_cols), default=2)

        if self.config.encoding_method == "label":
            return OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1)
        elif self.config.encoding_method == "onehot" or max_cats <= 10:
            return OneHotEncoder(handle_unknown="ignore", sparse_output=False, max_categories=20)
        else:
            return OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1)

    def _get_feature_names(
        self,
        preprocessor: ColumnTransformer,
        numeric_cols: list,
        categorical_cols: list,
    ) -> List[str]:
        """Extract feature names after transformation."""
        names = []
        for name, transformer, cols in preprocessor.transformers_:
            if name == "numeric":
                names.extend(cols)
            elif name == "categorical":
                try:
                    encoder = transformer.named_steps["encoder"]
                    if hasattr(encoder, "get_feature_names_out"):
                        names.extend(encoder.get_feature_names_out(cols).tolist())
                    else:
                        names.extend(cols)
                except Exception:
                    names.extend(cols)
        return names
