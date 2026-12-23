"""Production inference and local SHAP explanation helper for Streamlit."""

import json
from typing import Any

import joblib
import numpy as np
import pandas as pd
import shap
import sklearn

from src.config import BEST_MODEL_PATH, FEATURE_SCHEMA, MODEL_METADATA_PATH
from src.models.explain_model import aggregate_shap_to_raw_features
from src.utils.logger import get_logger

logger = get_logger(__name__)


def load_model_bundle() -> tuple[Any, dict[str, Any]]:
    """Load the trained pipeline and metadata with version & schema checks."""
    if not BEST_MODEL_PATH.exists():
        raise FileNotFoundError(
            f"Trained model file not found at {BEST_MODEL_PATH}. "
            "Run `python -m src.models.train_models` first."
        )
    if not MODEL_METADATA_PATH.exists():
        raise FileNotFoundError(
            f"Model metadata not found at {MODEL_METADATA_PATH}."
        )

    with open(MODEL_METADATA_PATH, encoding="utf-8") as f:
        metadata = json.load(f)

    expected_sk = metadata.get("scikit_learn_version")
    if expected_sk and expected_sk != sklearn.__version__:
        logger.warning(
            "scikit-learn version mismatch: trained with %s, running with %s.",
            expected_sk,
            sklearn.__version__,
        )

    model = joblib.load(BEST_MODEL_PATH)
    return model, metadata


def classify_risk_tier(probability: float) -> tuple[str, str]:
    """Map predicted positive probability (0-1) to a human-readable risk tier."""
    if probability >= 0.70:
        return "High Risk", "error"
    if probability >= 0.40:
        return "Moderate Risk", "warning"
    return "Low Risk", "success"


def predict_with_explanation(
    model: Any,
    input_df: pd.DataFrame,
    top_n: int = 8,
) -> dict[str, Any]:
    """Run prediction and compute local SHAP feature contributions for a single patient row."""
    pred = int(model.predict(input_df)[0])
    classes = list(model.classes_)
    pos_idx = classes.index(1)
    prob = float(model.predict_proba(input_df)[0][pos_idx])
    risk_label, risk_style = classify_risk_tier(prob)

    contributions_df = pd.DataFrame()
    try:
        preprocessor = model.named_steps["preprocessor"]
        classifier = model.named_steps["classifier"]
        encoded_names = list(preprocessor.get_feature_names_out())
        X_enc = preprocessor.transform(input_df)

        explainer = shap.TreeExplainer(classifier)
        raw_shap = explainer.shap_values(X_enc)
        if isinstance(raw_shap, list):
            shap_matrix = np.asarray(raw_shap[1])
        elif getattr(raw_shap, "ndim", 2) == 3:
            shap_matrix = np.asarray(raw_shap[:, :, 1])
        else:
            shap_matrix = np.asarray(raw_shap)

        raw_shap_df = aggregate_shap_to_raw_features(shap_matrix, encoded_names)
        row_shap = raw_shap_df.iloc[0]

        rows = []
        for feat, val in row_shap.items():
            label = FEATURE_SCHEMA.get(feat, {}).get("label", feat)
            rows.append(
                {
                    "Feature": feat,
                    "Label": label,
                    "Input_Value": input_df.iloc[0][feat],
                    "SHAP_Impact": float(val),
                    "Abs_Impact": abs(float(val)),
                    "Direction": "Increases Risk" if val >= 0 else "Decreases Risk",
                }
            )
        contributions_df = (
            pd.DataFrame(rows)
            .sort_values("Abs_Impact", ascending=False)
            .head(top_n)
            .reset_index(drop=True)
        )
    except Exception as exc:
        logger.warning("Local SHAP explanation skipped: %s", exc)

    return {
        "prediction": pred,
        "probability": prob,
        "risk_label": risk_label,
        "risk_style": risk_style,
        "contributions": contributions_df,
    }
