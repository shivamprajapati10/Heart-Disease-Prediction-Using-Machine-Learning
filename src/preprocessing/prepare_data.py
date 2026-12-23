"""CLI script to run data preprocessing, VIF, and feature selection analysis."""

import joblib
import pandas as pd

from src.config import (
    CATEGORICAL_FEATURES,
    PREPROCESSING_DIR,
    PREPROCESSOR_PATH,
    ensure_directories,
)
from src.preprocessing.pipeline import (
    build_preprocessor,
    compute_mutual_info_ranking,
    compute_vif,
    load_and_validate_dataset,
    split_data,
)
from src.utils.logger import get_logger

logger = get_logger(__name__)


def main() -> None:
    """Execute preprocessing, save fitted pipeline, and generate feature diagnostics."""
    ensure_directories()

    _, X, y = load_and_validate_dataset()
    X_train, X_test, y_train, y_test = split_data(X, y)

    logger.info(
        "Split dataset -> Train: %d rows, Test: %d rows", len(X_train), len(X_test)
    )

    # Save categorical value audit
    category_audit = pd.DataFrame(
        {
            "Feature": CATEGORICAL_FEATURES,
            "Unique_Values": [
                ", ".join(map(str, sorted(X[col].dropna().unique())))
                for col in CATEGORICAL_FEATURES
            ],
        }
    )
    category_audit.to_csv(PREPROCESSING_DIR / "categorical_value_audit.csv", index=False)

    # Multicollinearity (VIF) analysis on training numeric features
    vif_df = compute_vif(X_train)
    vif_df.to_csv(PREPROCESSING_DIR / "vif_analysis.csv", index=False)
    logger.info("VIF analysis saved (max VIF = %.2f).", vif_df["VIF"].max())

    # Fit preprocessor ONLY on training data to prevent data leakage
    preprocessor = build_preprocessor()
    X_train_arr = preprocessor.fit_transform(X_train)
    X_test_arr = preprocessor.transform(X_test)

    feature_names = list(preprocessor.get_feature_names_out())
    X_train_df = pd.DataFrame(X_train_arr, columns=feature_names, index=X_train.index)
    X_test_df = pd.DataFrame(X_test_arr, columns=feature_names, index=X_test.index)

    # Mutual information feature ranking on training split
    mi_df = compute_mutual_info_ranking(X_train_df, y_train)
    mi_df.to_csv(PREPROCESSING_DIR / "mutual_info_ranking.csv", index=False)

    # Save processed datasets and fitted preprocessor
    X_train_df.to_csv(PREPROCESSING_DIR / "X_train_processed.csv", index=False)
    X_test_df.to_csv(PREPROCESSING_DIR / "X_test_processed.csv", index=False)
    y_train.to_csv(PREPROCESSING_DIR / "y_train.csv", index=False)
    y_test.to_csv(PREPROCESSING_DIR / "y_test.csv", index=False)

    joblib.dump(preprocessor, PREPROCESSOR_PATH)
    joblib.dump(preprocessor, PREPROCESSING_DIR / "preprocessor.pkl")

    logger.info(
        "Preprocessing complete: %d raw features -> %d encoded features.",
        X.shape[1],
        X_train_df.shape[1],
    )


if __name__ == "__main__":
    main()
