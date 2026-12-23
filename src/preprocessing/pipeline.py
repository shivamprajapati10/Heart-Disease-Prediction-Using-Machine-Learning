"""Reusable, leak-free preprocessing, multicollinearity, and input validation pipeline."""

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.feature_selection import mutual_info_classif
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from src.config import (
    ALL_FEATURES,
    CATEGORICAL_FEATURES,
    DATA_PATH,
    FEATURE_SCHEMA,
    NUMERIC_FEATURES,
    RANDOM_STATE,
    TARGET,
    TEST_SIZE,
)
from src.utils.logger import get_logger

logger = get_logger(__name__)


def load_and_validate_dataset(
    data_path: Path = DATA_PATH,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.Series]:
    """Load the raw dataset and validate target and feature schema."""
    if not data_path.exists():
        raise FileNotFoundError(f"Dataset not found at: {data_path}")

    df = pd.read_csv(data_path)
    if df.empty:
        raise ValueError("Loaded dataset is empty.")

    if TARGET not in df.columns:
        raise ValueError(f"Target column '{TARGET}' not found in dataset.")

    if df[TARGET].isna().any():
        raise ValueError("Target column contains missing values.")

    unique_targets = set(df[TARGET].unique())
    if unique_targets != {0, 1}:
        raise ValueError(
            f"Expected binary target values {{0, 1}}, found {unique_targets}."
        )

    missing_cols = set(ALL_FEATURES) - set(df.columns)
    if missing_cols:
        raise ValueError(f"Missing required feature columns: {sorted(missing_cols)}")

    X = df[ALL_FEATURES].copy()
    for col in ALL_FEATURES:
        X[col] = pd.to_numeric(X[col], errors="raise")

    if X.isna().all().any():
        empty_cols = X.columns[X.isna().all()].tolist()
        raise ValueError(f"Feature columns are entirely empty: {empty_cols}")

    y = df[TARGET].astype(int)
    logger.info("Loaded dataset with shape %s (%d features).", df.shape, len(ALL_FEATURES))
    return df, X, y


def split_data(
    X: pd.DataFrame,
    y: pd.Series,
    test_size: float = TEST_SIZE,
    random_state: int = RANDOM_STATE,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]:
    """Create a reproducible stratified train-test split."""
    return train_test_split(
        X,
        y,
        test_size=test_size,
        random_state=random_state,
        stratify=y,
    )


def build_preprocessor() -> ColumnTransformer:
    """Build the scikit-learn ColumnTransformer for numeric and categorical features."""
    numeric_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )

    categorical_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            (
                "encoder",
                OneHotEncoder(handle_unknown="ignore", sparse_output=False),
            ),
        ]
    )

    return ColumnTransformer(
        transformers=[
            ("numeric", numeric_pipeline, NUMERIC_FEATURES),
            ("categorical", categorical_pipeline, CATEGORICAL_FEATURES),
        ],
        remainder="drop",
    )


def compute_vif(X_train: pd.DataFrame) -> pd.DataFrame:
    """Compute Variance Inflation Factor (VIF) for continuous numeric features on training data."""
    numeric_df = X_train[NUMERIC_FEATURES].dropna()
    vif_rows: list[dict[str, Any]] = []

    for col in NUMERIC_FEATURES:
        other_cols = [c for c in NUMERIC_FEATURES if c != col]
        reg = LinearRegression()
        reg.fit(numeric_df[other_cols], numeric_df[col])
        r2 = reg.score(numeric_df[other_cols], numeric_df[col])
        vif = float(1.0 / max(1.0 - r2, 1e-9))
        vif_rows.append(
            {
                "Feature": col,
                "R_Squared": round(float(r2), 4),
                "VIF": round(vif, 4),
                "Multicollinearity_Flag": "High (>5)" if vif > 5.0 else "Low (<=5)",
            }
        )

    return pd.DataFrame(vif_rows).sort_values("VIF", ascending=False).reset_index(drop=True)


def compute_mutual_info_ranking(
    X_train_processed: pd.DataFrame,
    y_train: pd.Series,
    random_state: int = RANDOM_STATE,
) -> pd.DataFrame:
    """Rank processed features using mutual information on the training split."""
    scores = mutual_info_classif(
        X_train_processed, y_train, random_state=random_state
    )
    return (
        pd.DataFrame(
            {
                "Processed_Feature": X_train_processed.columns,
                "Mutual_Info_Score": scores,
            }
        )
        .sort_values("Mutual_Info_Score", ascending=False)
        .reset_index(drop=True)
    )


def validate_user_input(
    payload: dict[str, Any],
) -> tuple[bool, list[str], pd.DataFrame]:
    """Validate raw user inputs against FEATURE_SCHEMA and return a model-ready DataFrame."""
    errors: list[str] = []
    cleaned: dict[str, float | int] = {}

    for feature in ALL_FEATURES:
        spec = FEATURE_SCHEMA[feature]
        value = payload.get(feature)

        if value is None or (isinstance(value, float) and np.isnan(value)):
            errors.append(f"'{spec['label']}' is required.")
            continue

        if spec["type"] in ("int", "float"):
            try:
                num_val = int(value) if spec["type"] == "int" else float(value)
            except (TypeError, ValueError):
                errors.append(f"'{spec['label']}' must be a valid number.")
                continue

            if num_val < spec["min"] or num_val > spec["max"]:
                errors.append(
                    f"'{spec['label']}' must be between {spec['min']} and {spec['max']}."
                )
                continue
            cleaned[feature] = num_val
        else:
            allowed_codes = set(spec["options"].values())
            try:
                code_val = int(value)
            except (TypeError, ValueError):
                errors.append(f"'{spec['label']}' has an invalid selection.")
                continue

            if code_val not in allowed_codes:
                errors.append(
                    f"'{spec['label']}' code {code_val} is not in allowed values {sorted(allowed_codes)}."
                )
                continue
            cleaned[feature] = code_val

    if errors:
        return False, errors, pd.DataFrame()

    df_row = pd.DataFrame([[cleaned[f] for f in ALL_FEATURES]], columns=ALL_FEATURES)
    return True, [], df_row
