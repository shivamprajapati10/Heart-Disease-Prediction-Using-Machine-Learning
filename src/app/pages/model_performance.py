"""Page 4: Model Performance & Evaluation."""

import json
from typing import Any

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from src.config import MODEL_REPORTS_DIR


def render(metadata: dict[str, Any]) -> None:
    """Render the Model Performance page."""
    st.title("📈 Model Performance & Comparison")
    st.markdown(
        f"Selected production model: **{metadata.get('model_name', 'N/A')}** "
        f"(`{metadata.get('classifier_class', '')}`)"
    )

    st.info(
        "**Why Recall & False Negatives Matter in Healthcare:** In heart disease risk screening, "
        "a **False Negative** (predicting low risk for a patient who actually has heart disease) "
        "carries far higher clinical risk than a False Positive. Therefore, model selection "
        "prioritizes **Recall**, **ROC-AUC**, and **PR-AUC** alongside F1-Score rather than Accuracy alone."
    )

    test_comp_path = MODEL_REPORTS_DIR / "test_model_comparison.csv"
    cv_comp_path = MODEL_REPORTS_DIR / "model_comparison.csv"
    cm_path = MODEL_REPORTS_DIR / "best_model_confusion_matrix.csv"
    roc_path = MODEL_REPORTS_DIR / "roc_curves_data.json"
    pr_path = MODEL_REPORTS_DIR / "pr_curves_data.json"

    if test_comp_path.exists():
        st.subheader("Held-Out Test Set Comparison")
        test_df = pd.read_csv(test_comp_path)
        st.dataframe(test_df, use_container_width=True, hide_index=True)

        melted = test_df.melt(
            id_vars="Model",
            value_vars=["Precision", "Recall", "F1_Score", "ROC_AUC"],
            var_name="Metric",
            value_name="Score",
        )
        fig_bar = px.bar(
            melted,
            x="Model",
            y="Score",
            color="Metric",
            barmode="group",
            title="Test Set Metrics Across Models",
        )
        fig_bar.update_layout(height=420, yaxis_range=[0, 1.05])
        st.plotly_chart(fig_bar, use_container_width=True)

    col_cm, col_cv = st.columns(2)
    with col_cm:
        st.subheader("Best Model Confusion Matrix")
        if cm_path.exists():
            cm_df = pd.read_csv(cm_path, index_col=0)
            fig_cm = px.imshow(
                cm_df.values,
                x=list(cm_df.columns),
                y=list(cm_df.index),
                text_auto=True,
                color_continuous_scale="Blues",
                title="Confusion Matrix (Test Set)",
            )
            fig_cm.update_layout(height=360)
            st.plotly_chart(fig_cm, use_container_width=True)

    with col_cv:
        st.subheader("5-Fold Stratified Cross-Validation")
        if cv_comp_path.exists():
            cv_df = pd.read_csv(cv_comp_path)
            cols = [c for c in ["Model", "accuracy_mean", "precision_mean", "recall_mean", "f1_mean", "roc_auc_mean", "pr_auc_mean"] if c in cv_df.columns]
            st.dataframe(cv_df[cols].round(4), use_container_width=True, hide_index=True)

    col_roc, col_pr = st.columns(2)
    with col_roc:
        if roc_path.exists():
            roc_data = json.loads(roc_path.read_text(encoding="utf-8"))
            fig_roc = go.Figure()
            for name, curve in roc_data.items():
                fig_roc.add_trace(
                    go.Scatter(
                        x=curve["fpr"],
                        y=curve["tpr"],
                        mode="lines",
                        name=f"{name} (AUC={curve['auc']:.4f})",
                    )
                )
            fig_roc.add_trace(
                go.Scatter(
                    x=[0, 1],
                    y=[0, 1],
                    mode="lines",
                    line=dict(dash="dash", color="gray"),
                    name="Random Baseline",
                )
            )
            fig_roc.update_layout(
                title="ROC Curves (Test Set)",
                xaxis_title="False Positive Rate",
                yaxis_title="True Positive Rate (Recall)",
                height=420,
            )
            st.plotly_chart(fig_roc, use_container_width=True)

    with col_pr:
        if pr_path.exists():
            pr_data = json.loads(pr_path.read_text(encoding="utf-8"))
            fig_pr = go.Figure()
            for name, curve in pr_data.items():
                fig_pr.add_trace(
                    go.Scatter(
                        x=curve["recall"],
                        y=curve["precision"],
                        mode="lines",
                        name=f"{name} (AP={curve['auc']:.4f})",
                    )
                )
            fig_pr.update_layout(
                title="Precision-Recall Curves (Test Set)",
                xaxis_title="Recall",
                yaxis_title="Precision",
                height=420,
            )
            st.plotly_chart(fig_pr, use_container_width=True)

    cls_path = MODEL_REPORTS_DIR / "classification_report.txt"
    if cls_path.exists():
        with st.expander("View Full Classification Report"):
            st.code(cls_path.read_text(encoding="utf-8"))
