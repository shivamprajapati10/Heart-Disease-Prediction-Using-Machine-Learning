"""Main Streamlit entry point for the Heart Disease Prediction dashboard."""

import sys
from pathlib import Path

import streamlit as st

ROOT_DIR = Path(__file__).resolve().parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src.app.pages import (
    about,
    data_analysis,
    explainable_ai,
    home,
    model_performance,
    predict,
)
from src.app.styles import apply_custom_css
from src.models.predictor import load_model_bundle

st.set_page_config(
    page_title="Heart Disease Risk Prediction",
    page_icon="❤️",
    layout="wide",
    initial_sidebar_state="expanded",
)

apply_custom_css()


@st.cache_resource
def get_cached_model_bundle():
    """Load and cache the trained model pipeline and metadata once per session."""
    return load_model_bundle()


try:
    model, metadata = get_cached_model_bundle()
except Exception as error:
    st.error("Failed to load the trained model bundle.")
    st.exception(error)
    st.stop()

st.sidebar.title("❤️ Heart Disease AI")
st.sidebar.caption("Clinical Risk Screening & XAI")

PAGES = [
    "🏠 Home Dashboard",
    "🩺 Heart Disease Prediction",
    "📊 Data Analysis",
    "📈 Model Performance",
    "🧠 Explainable AI",
    "ℹ️ About Project",
]

selected_page = st.sidebar.radio("Navigation", PAGES, label_visibility="collapsed")

st.sidebar.divider()
st.sidebar.markdown(
    f"**Active Model:** `{metadata.get('model_name', 'N/A')}`  \n"
    f"**Test Recall:** `{metadata.get('test_metrics', {}).get('recall', 0) * 100:.2f}%`  \n"
    f"**Test ROC-AUC:** `{metadata.get('test_metrics', {}).get('roc_auc', 0):.4f}`"
)

if selected_page == "🏠 Home Dashboard":
    home.render(metadata)
elif selected_page == "🩺 Heart Disease Prediction":
    predict.render(model, metadata)
elif selected_page == "📊 Data Analysis":
    data_analysis.render()
elif selected_page == "📈 Model Performance":
    model_performance.render(metadata)
elif selected_page == "🧠 Explainable AI":
    explainable_ai.render(metadata)
elif selected_page == "ℹ️ About Project":
    about.render(metadata)
