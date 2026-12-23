"""Page 2: Heart Disease Prediction with input validation and local SHAP explanation."""

from typing import Any

import plotly.express as px
import streamlit as st

from src.app.styles import render_disclaimer
from src.config import FEATURE_SCHEMA
from src.models.predictor import predict_with_explanation
from src.preprocessing.pipeline import validate_user_input


def _render_input_widget(feature: str, default_mode: bool) -> Any:
    """Render an individual input widget from FEATURE_SCHEMA."""
    spec = FEATURE_SCHEMA[feature]
    if spec["type"] == "int":
        return st.number_input(
            spec["label"],
            min_value=int(spec["min"]),
            max_value=int(spec["max"]),
            value=int(spec["default"]) if default_mode else None,
            step=1,
            key=f"pred_{feature}",
            help=spec["help"],
        )
    if spec["type"] == "float":
        return st.number_input(
            spec["label"],
            min_value=float(spec["min"]),
            max_value=float(spec["max"]),
            value=float(spec["default"]) if default_mode else None,
            step=0.1,
            key=f"pred_{feature}",
            help=spec["help"],
        )
    options = spec["options"]
    option_keys = list(options.keys())
    default_idx = option_keys.index(spec["default"]) if default_mode else None
    selected = st.selectbox(
        spec["label"],
        options=option_keys,
        index=default_idx,
        placeholder="Select an option",
        key=f"pred_{feature}",
        help=spec["help"],
    )
    return options[selected] if selected is not None else None


def render(model: Any, metadata: dict[str, Any]) -> None:
    """Render the Heart Disease Prediction page."""
    st.title("🩺 Heart Disease Risk Prediction")
    st.markdown(
        f"Enter patient clinical attributes below to generate a risk estimate using "
        f"**{metadata.get('model_name', 'Best Model')}** with local SHAP explanation."
    )

    prefill = st.toggle("Pre-fill with sample patient profile", value=True)
    payload: dict[str, Any] = {}

    st.subheader("1. Demographics & Body Composition")
    c1, c2, c3 = st.columns(3)
    with c1:
        payload["age"] = _render_input_widget("age", prefill)
    with c2:
        payload["sex"] = _render_input_widget("sex", prefill)
    with c3:
        payload["bmi"] = _render_input_widget("bmi", prefill)

    st.subheader("2. Symptoms & Exercise Stress Metrics")
    c4, c5 = st.columns(2)
    with c4:
        payload["chest_pain_type"] = _render_input_widget("chest_pain_type", prefill)
        payload["exercise_angina"] = _render_input_widget("exercise_angina", prefill)
        payload["max_heart_rate"] = _render_input_widget("max_heart_rate", prefill)
    with c5:
        payload["oldpeak"] = _render_input_widget("oldpeak", prefill)
        payload["st_slope"] = _render_input_widget("st_slope", prefill)

    st.subheader("3. Clinical & Laboratory Measurements")
    c6, c7 = st.columns(2)
    with c6:
        payload["resting_bp"] = _render_input_widget("resting_bp", prefill)
        payload["cholesterol"] = _render_input_widget("cholesterol", prefill)
        payload["fasting_blood_sugar"] = _render_input_widget("fasting_blood_sugar", prefill)
    with c7:
        payload["resting_ecg"] = _render_input_widget("resting_ecg", prefill)
        payload["num_major_vessels"] = _render_input_widget("num_major_vessels", prefill)
        payload["thalassemia"] = _render_input_widget("thalassemia", prefill)

    st.subheader("4. Medical History & Lifestyle")
    c8, c9 = st.columns(2)
    with c8:
        payload["smoking"] = _render_input_widget("smoking", prefill)
        payload["diabetes"] = _render_input_widget("diabetes", prefill)
        payload["hypertension"] = _render_input_widget("hypertension", prefill)
    with c9:
        payload["family_history"] = _render_input_widget("family_history", prefill)
        payload["physical_activity"] = _render_input_widget("physical_activity", prefill)

    st.divider()
    if st.button("🔍 Predict Heart Disease Risk", type="primary", use_container_width=True):
        is_valid, errors, input_df = validate_user_input(payload)
        if not is_valid:
            for err in errors:
                st.warning(err)
            st.stop()

        with st.spinner("Running prediction and SHAP feature attribution..."):
            result = predict_with_explanation(model, input_df)

        prob_pct = result["probability"] * 100.0
        st.subheader("Prediction Result")

        r1, r2, r3 = st.columns(3)
        r1.metric("Predicted Class", "Heart Disease (1)" if result["prediction"] == 1 else "No Heart Disease (0)")
        r2.metric("Estimated Probability", f"{prob_pct:.2f}%")
        r3.metric("Risk Tier", result["risk_label"])

        if result["risk_style"] == "error":
            st.error(f"High estimated risk ({prob_pct:.2f}%). Please consult a qualified clinician.")
        elif result["risk_style"] == "warning":
            st.warning(f"Moderate estimated risk ({prob_pct:.2f}%). Further clinical evaluation is advised.")
        else:
            st.success(f"Low estimated risk ({prob_pct:.2f}%). Continue routine preventive care.")

        st.progress(min(max(result["probability"], 0.0), 1.0))

        contrib_df = result["contributions"]
        if not contrib_df.empty:
            st.subheader("Why Did the Model Make This Prediction?")
            st.caption("Top clinical features driving this individual prediction (SHAP log-odds impact):")
            plot_df = contrib_df.sort_values("SHAP_Impact", ascending=True)
            fig = px.bar(
                plot_df,
                x="SHAP_Impact",
                y="Label",
                orientation="h",
                color="Direction",
                color_discrete_map={
                    "Increases Risk": "#D64550",
                    "Decreases Risk": "#2E86AB",
                },
                title="Local Feature Contributions (SHAP)",
            )
            fig.update_layout(height=380, margin=dict(l=10, r=10, t=40, b=10))
            st.plotly_chart(fig, use_container_width=True)

        with st.expander("View validated model input payload"):
            st.dataframe(input_df, use_container_width=True, hide_index=True)

    render_disclaimer()
