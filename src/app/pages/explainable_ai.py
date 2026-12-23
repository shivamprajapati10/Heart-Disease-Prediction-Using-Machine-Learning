"""Page 5: Explainable AI (Global SHAP & Permutation Importance)."""

from typing import Any

import pandas as pd
import plotly.express as px
import streamlit as st

from src.config import EXPLAINABILITY_DIR


def render(metadata: dict[str, Any]) -> None:
    """Render the Explainable AI page."""
    st.title("🧠 Explainable AI (XAI)")
    st.markdown(
        f"Understanding which clinical features drive **{metadata.get('model_name', 'Best Model')}** "
        "predictions globally using **SHAP** and **Permutation Importance**."
    )

    shap_csv = EXPLAINABILITY_DIR / "shap_global_importance.csv"
    perm_csv = EXPLAINABILITY_DIR / "permutation_feature_importance.csv"

    col1, col2 = st.columns(2)
    with col1:
        st.subheader("Global SHAP Importance")
        if shap_csv.exists():
            shap_df = pd.read_csv(shap_csv).head(15).sort_values("Mean_Abs_SHAP", ascending=True)
            fig_shap = px.bar(
                shap_df,
                x="Mean_Abs_SHAP",
                y="Feature",
                orientation="h",
                color_discrete_sequence=["#D64550"],
                title="Top 15 Features by Mean |SHAP Value|",
            )
            fig_shap.update_layout(height=480)
            st.plotly_chart(fig_shap, use_container_width=True)

    with col2:
        st.subheader("Permutation Importance")
        if perm_csv.exists():
            perm_df = pd.read_csv(perm_csv).head(15).sort_values("Importance_Mean", ascending=True)
            fig_perm = px.bar(
                perm_df,
                x="Importance_Mean",
                y="Feature",
                error_x="Importance_Std",
                orientation="h",
                color_discrete_sequence=["#2E86AB"],
                title="Top 15 Features by Permutation Importance (PR-AUC Drop)",
            )
            fig_perm.update_layout(height=480)
            st.plotly_chart(fig_perm, use_container_width=True)

    st.subheader("How to Interpret These Explanations")
    st.markdown(
        """
        - **SHAP (SHapley Additive exPlanations)** measures each clinical feature's average marginal
          contribution to predicted heart disease log-odds across the test sample.
        - **Permutation Importance** measures how much the model's Average Precision (PR-AUC) drops
          when a single feature's values are randomly shuffled.
        - **Individual Patient Explanations** are available live on the **Heart Disease Prediction** page
          immediately after submitting a patient profile.
        """
    )
