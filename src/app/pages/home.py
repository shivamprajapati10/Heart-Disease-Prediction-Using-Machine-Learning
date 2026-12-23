"""Page 1: Home Dashboard."""

import json
from typing import Any

import pandas as pd
import streamlit as st

from src.app.styles import render_disclaimer, render_kpi_card
from src.config import EDA_DIR, MODEL_REPORTS_DIR


def render(metadata: dict[str, Any]) -> None:
    """Render the Home Dashboard page."""
    st.markdown(
        """
        <div class="hero-card">
            <h1>❤️ Heart Disease Risk Prediction Platform</h1>
            <p>
                An end-to-end Machine Learning &amp; Explainable AI clinical decision-support
                dashboard built with Scikit-Learn, Gradient Boosting / XGBoost / LightGBM,
                SHAP, Plotly, and Streamlit.
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    eda_summary_path = EDA_DIR / "eda_summary.json"
    eda_summary = (
        json.loads(eda_summary_path.read_text(encoding="utf-8"))
        if eda_summary_path.exists()
        else {}
    )
    test_metrics = metadata.get("test_metrics", {})

    col1, col2, col3, col4 = st.columns(4)
    with col1:
        render_kpi_card(
            "Dataset Records",
            f"{eda_summary.get('rows', 10000):,}",
            f"{eda_summary.get('feature_count', 19)} clinical features",
        )
    with col2:
        render_kpi_card(
            "Best Model",
            metadata.get("classifier_class", "N/A"),
            metadata.get("model_name", ""),
        )
    with col3:
        render_kpi_card(
            "Test Recall",
            f"{test_metrics.get('recall', 0.0) * 100:.2f}%",
            "Minimizes false negatives",
        )
    with col4:
        render_kpi_card(
            "Test ROC-AUC",
            f"{test_metrics.get('roc_auc', 0.0):.4f}",
            f"PR-AUC: {test_metrics.get('pr_auc', 0.0):.4f}",
        )

    st.subheader("Model Performance Overview")
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Accuracy", f"{test_metrics.get('accuracy', 0.0) * 100:.2f}%")
    m2.metric("Precision", f"{test_metrics.get('precision', 0.0) * 100:.2f}%")
    m3.metric("F1-Score", f"{test_metrics.get('f1_score', 0.0) * 100:.2f}%")
    m4.metric("Balanced Accuracy", f"{test_metrics.get('balanced_accuracy', 0.0) * 100:.2f}%")

    comp_path = MODEL_REPORTS_DIR / "test_model_comparison.csv"
    if comp_path.exists():
        st.subheader("Model Leaderboard (Held-Out Test Set)")
        comp_df = pd.read_csv(comp_path)
        st.dataframe(
            comp_df.style.format(
                {
                    "Accuracy": "{:.4f}",
                    "Balanced_Accuracy": "{:.4f}",
                    "Precision": "{:.4f}",
                    "Recall": "{:.4f}",
                    "F1_Score": "{:.4f}",
                    "ROC_AUC": "{:.4f}",
                    "PR_AUC": "{:.4f}",
                }
            ),
            use_container_width=True,
            hide_index=True,
        )

    st.subheader("End-to-End ML Workflow")
    w1, w2, w3, w4 = st.columns(4)
    w1.info("**1. Data & EDA**\n\n10,000 records audited for missing values, duplicates, outliers, and class balance.")
    w2.info("**2. Preprocessing**\n\nStratified split, median/mode imputation, scaling, one-hot encoding, and VIF checks.")
    w3.info("**3. Tuning & Evaluation**\n\n5-fold Stratified CV across 8 algorithms + `RandomizedSearchCV` tuning.")
    w4.info("**4. Explainable AI**\n\nGlobal Permutation Importance & SHAP values plus per-patient risk drivers.")

    render_disclaimer()
