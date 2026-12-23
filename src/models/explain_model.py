"""Explainable AI module: Permutation Importance and SHAP global explanations."""

import json

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap
from sklearn.inspection import permutation_importance
from sklearn.pipeline import Pipeline

from src.config import (
    ALL_FEATURES,
    BEST_MODEL_PATH,
    EXPLAINABILITY_DIR,
    MODEL_METADATA_PATH,
    RANDOM_STATE,
    ensure_directories,
)
from src.preprocessing.pipeline import load_and_validate_dataset, split_data
from src.utils.logger import get_logger

logger = get_logger(__name__)


def map_encoded_feature_to_raw(encoded_name: str) -> str:
    """Map a ColumnTransformer output feature name back to its original raw feature."""
    clean = encoded_name.replace("numeric__", "").replace("categorical__", "")
    if clean in ALL_FEATURES:
        return clean
    for raw_feat in sorted(ALL_FEATURES, key=len, reverse=True):
        if clean.startswith(f"{raw_feat}_"):
            return raw_feat
    return clean


def aggregate_shap_to_raw_features(
    shap_values: np.ndarray,
    encoded_feature_names: list[str],
) -> pd.DataFrame:
    """Aggregate encoded-feature SHAP values back to the 19 raw clinical features."""
    raw_groups: dict[str, np.ndarray] = {}
    for idx, enc_name in enumerate(encoded_feature_names):
        raw_name = map_encoded_feature_to_raw(enc_name)
        if raw_name not in raw_groups:
            raw_groups[raw_name] = np.zeros(shap_values.shape[0], dtype=float)
        raw_groups[raw_name] += shap_values[:, idx]

    return pd.DataFrame(raw_groups)


def main() -> None:
    """Generate Permutation Importance and SHAP global explainability reports and plots."""
    ensure_directories()
    _, X, y = load_and_validate_dataset()
    _, X_test, _, y_test = split_data(X, y)

    best_model: Pipeline = joblib.load(BEST_MODEL_PATH)
    with open(MODEL_METADATA_PATH, encoding="utf-8") as f:
        metadata = json.load(f)
    model_name = metadata["model_name"]

    # 1. Permutation Importance on raw test features
    logger.info("Computing permutation importance for %s...", model_name)
    perm = permutation_importance(
        best_model,
        X_test,
        y_test,
        scoring="average_precision",
        n_repeats=10,
        random_state=RANDOM_STATE,
        n_jobs=-1,
    )
    perm_df = (
        pd.DataFrame(
            {
                "Feature": X_test.columns,
                "Importance_Mean": perm.importances_mean,
                "Importance_Std": perm.importances_std,
            }
        )
        .sort_values(by="Importance_Mean", ascending=False)
        .reset_index(drop=True)
    )
    perm_df.to_csv(EXPLAINABILITY_DIR / "permutation_feature_importance.csv", index=False)

    plot_df = perm_df.sort_values(by="Importance_Mean", ascending=True)
    plt.figure(figsize=(10, 7))
    plt.barh(
        plot_df["Feature"],
        plot_df["Importance_Mean"],
        xerr=plot_df["Importance_Std"],
        color="#2E86AB",
        capsize=3,
    )
    plt.xlabel("Decrease in Average Precision After Permutation")
    plt.ylabel("Clinical Feature")
    plt.title(f"{model_name} - Permutation Feature Importance", fontweight="bold")
    plt.tight_layout()
    plt.savefig(EXPLAINABILITY_DIR / "feature_importance.png", dpi=300, bbox_inches="tight")
    plt.close()

    # 2. SHAP Global Analysis
    logger.info("Computing SHAP values...")
    preprocessor = best_model.named_steps["preprocessor"]
    classifier = best_model.named_steps["classifier"]
    encoded_names = list(preprocessor.get_feature_names_out())

    sample_X = X_test.sample(n=min(500, len(X_test)), random_state=RANDOM_STATE)
    X_sample_enc = preprocessor.transform(sample_X)

    explainer = shap.TreeExplainer(classifier)
    raw_shap = explainer.shap_values(X_sample_enc)
    if isinstance(raw_shap, list):
        shap_matrix = np.asarray(raw_shap[1])
    elif getattr(raw_shap, "ndim", 2) == 3:
        shap_matrix = np.asarray(raw_shap[:, :, 1])
    else:
        shap_matrix = np.asarray(raw_shap)

    raw_shap_df = aggregate_shap_to_raw_features(shap_matrix, encoded_names)
    mean_abs_shap = (
        pd.DataFrame(
            {
                "Feature": raw_shap_df.columns,
                "Mean_Abs_SHAP": np.abs(raw_shap_df.values).mean(axis=0),
            }
        )
        .sort_values(by="Mean_Abs_SHAP", ascending=False)
        .reset_index(drop=True)
    )
    mean_abs_shap.to_csv(EXPLAINABILITY_DIR / "shap_global_importance.csv", index=False)

    # SHAP Bar Plot
    shap_plot_df = mean_abs_shap.sort_values(by="Mean_Abs_SHAP", ascending=True)
    plt.figure(figsize=(10, 7))
    plt.barh(shap_plot_df["Feature"], shap_plot_df["Mean_Abs_SHAP"], color="#D64550")
    plt.xlabel("Mean |SHAP Value| (Impact on Model Output)")
    plt.ylabel("Clinical Feature")
    plt.title(f"{model_name} - Global SHAP Feature Importance", fontweight="bold")
    plt.tight_layout()
    plt.savefig(EXPLAINABILITY_DIR / "shap_summary.png", dpi=300, bbox_inches="tight")
    plt.close()

    summary = {
        "Model": model_name,
        "Importance_Method": "Permutation Importance + SHAP TreeExplainer",
        "Scoring_Metric": "Average Precision",
        "Evaluation_Samples": int(len(X_test)),
        "SHAP_Sample_Size": int(len(sample_X)),
        "Top_Permutation_Feature": str(perm_df.iloc[0]["Feature"]),
        "Top_SHAP_Feature": str(mean_abs_shap.iloc[0]["Feature"]),
    }
    pd.DataFrame([summary]).to_csv(EXPLAINABILITY_DIR / "explainability_summary.csv", index=False)
    logger.info(
        "Explainability complete. Top Permutation Feature: %s | Top SHAP Feature: %s",
        summary["Top_Permutation_Feature"],
        summary["Top_SHAP_Feature"],
    )


if __name__ == "__main__":
    main()
