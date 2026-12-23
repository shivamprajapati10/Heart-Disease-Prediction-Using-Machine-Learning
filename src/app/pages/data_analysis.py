"""Page 3: Interactive Exploratory Data Analysis."""

import json

import pandas as pd
import plotly.express as px
import streamlit as st

from src.config import DATA_PATH, EDA_DIR, NUMERIC_FEATURES, PREPROCESSING_DIR, TARGET


@st.cache_data
def _load_dataset() -> pd.DataFrame:
    return pd.read_csv(DATA_PATH)


def render() -> None:
    """Render the Data Analysis page."""
    st.title("📊 Exploratory Data Analysis")
    st.markdown("Interactive exploration of the 10,000-record Heart Disease dataset.")

    df = _load_dataset()
    eda_summary_path = EDA_DIR / "eda_summary.json"
    summary = (
        json.loads(eda_summary_path.read_text(encoding="utf-8"))
        if eda_summary_path.exists()
        else {}
    )

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Total Records", f"{len(df):,}")
    c2.metric("Missing Values", f"{summary.get('missing_values', int(df.isna().sum().sum()))}")
    c3.metric("Duplicate Rows", f"{summary.get('duplicate_rows', int(df.duplicated().sum()))}")
    c4.metric("Imbalance Ratio", f"{summary.get('imbalance_ratio', 0):.2f} : 1")

    tab1, tab2, tab3, tab4 = st.tabs(
        ["Target & Class Balance", "Feature Distributions", "Correlation Heatmap", "Outliers & VIF"]
    )

    with tab1:
        counts = df[TARGET].value_counts().sort_index().reset_index()
        counts.columns = ["Class", "Count"]
        counts["Label"] = counts["Class"].map({0: "No Heart Disease (0)", 1: "Heart Disease (1)"})
        fig = px.bar(
            counts,
            x="Label",
            y="Count",
            color="Label",
            text="Count",
            color_discrete_sequence=["#2E86AB", "#D64550"],
            title="Target Class Distribution",
        )
        fig.update_layout(showlegend=False, height=400)
        st.plotly_chart(fig, use_container_width=True)
        st.info(
            "Class imbalance (~80.4% positive vs ~19.6% negative) is handled during training "
            "using stratified splitting, class-weighted loss (`class_weight='balanced'`), and "
            "evaluation with Recall, ROC-AUC, and Precision-Recall AUC."
        )

    with tab2:
        selected_feat = st.selectbox("Select Continuous Feature", NUMERIC_FEATURES, index=0)
        col_a, col_b = st.columns(2)
        with col_a:
            fig_hist = px.histogram(
                df,
                x=selected_feat,
                color=df[TARGET].map({0: "No Disease (0)", 1: "Heart Disease (1)"}),
                barmode="overlay",
                nbins=30,
                color_discrete_sequence=["#2E86AB", "#D64550"],
                title=f"Distribution of {selected_feat}",
            )
            st.plotly_chart(fig_hist, use_container_width=True)
        with col_b:
            fig_box = px.box(
                df,
                x=df[TARGET].map({0: "No Disease (0)", 1: "Heart Disease (1)"}),
                y=selected_feat,
                color=df[TARGET].map({0: "No Disease (0)", 1: "Heart Disease (1)"}),
                color_discrete_sequence=["#2E86AB", "#D64550"],
                title=f"{selected_feat} vs Heart Disease",
            )
            fig_box.update_layout(showlegend=False, xaxis_title="Target Class")
            st.plotly_chart(fig_box, use_container_width=True)

    with tab3:
        corr = df.corr(numeric_only=True).round(2)
        fig_corr = px.imshow(
            corr,
            text_auto=True,
            aspect="auto",
            color_continuous_scale="RdBu_r",
            zmin=-1,
            zmax=1,
            title="Feature Correlation Matrix",
        )
        fig_corr.update_layout(height=680)
        st.plotly_chart(fig_corr, use_container_width=True)

    with tab4:
        outlier_path = EDA_DIR / "outlier_inspection.csv"
        vif_path = PREPROCESSING_DIR / "vif_analysis.csv"
        col_o, col_v = st.columns(2)
        with col_o:
            st.subheader("IQR Outlier Inspection")
            if outlier_path.exists():
                st.dataframe(pd.read_csv(outlier_path), use_container_width=True, hide_index=True)
        with col_v:
            st.subheader("Multicollinearity (VIF)")
            if vif_path.exists():
                st.dataframe(pd.read_csv(vif_path), use_container_width=True, hide_index=True)

    with st.expander("Preview Raw Dataset (First 50 Rows)"):
        st.dataframe(df.head(50), use_container_width=True)
