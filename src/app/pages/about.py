"""Page 6: About Project."""

from typing import Any

import streamlit as st

from src.app.styles import render_disclaimer
from src.config import GITHUB_REPO_URL


def render(metadata: dict[str, Any]) -> None:
    """Render the About Project page."""
    st.title("ℹ️ About This Project")

    st.markdown(
        """
        ### Project Objective
        This project upgrades a baseline Heart Disease Prediction model into an end-to-end,
        reproducible Machine Learning & Explainable AI application suitable for clinical
        risk-screening research and Data Science portfolio demonstration.

        ### Technologies Used
        - **Data & ML:** Python, Pandas, NumPy, Scikit-Learn, XGBoost, LightGBM
        - **Explainable AI:** SHAP (`TreeExplainer`), Permutation Importance
        - **Visualization & UI:** Streamlit, Plotly, Matplotlib, Seaborn
        - **Engineering & MLOps:** Modular `src/` architecture, `pathlib`, structured logging,
          JSON model metadata, and automated `pytest` verification.

        ### Machine Learning Workflow
        1. **Data Audit & EDA:** Missing value, duplicate, IQR outlier, and class imbalance checks.
        2. **Leak-Free Preprocessing:** Stratified 80/20 split, median/mode imputation, standard scaling,
           one-hot encoding, and Variance Inflation Factor (VIF) multicollinearity analysis.
        3. **Model Benchmarking & Tuning:** 5-fold Stratified CV across 8 algorithms + `RandomizedSearchCV`.
        4. **Medical-First Evaluation:** Selection based on ROC-AUC, Recall (minimizing false negatives),
           PR-AUC, and F1-Score.
        5. **Deployment:** Cached model & metadata loading on Streamlit Community Cloud.
        """
    )

    st.subheader("Saved Model Metadata")
    st.json(
        {
            "model_name": metadata.get("model_name"),
            "classifier_class": metadata.get("classifier_class"),
            "python_version": metadata.get("python_version"),
            "scikit_learn_version": metadata.get("scikit_learn_version"),
            "trained_at_utc": metadata.get("trained_at_utc"),
            "best_params": metadata.get("best_params"),
        }
    )

    st.markdown(f"**GitHub Repository:** [{GITHUB_REPO_URL}]({GITHUB_REPO_URL})")
    render_disclaimer()
