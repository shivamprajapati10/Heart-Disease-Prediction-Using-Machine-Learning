"""Custom CSS styling and reusable UI components for the Streamlit dashboard."""

import streamlit as st

from src.config import MEDICAL_DISCLAIMER


def apply_custom_css() -> None:
    """Inject clean, responsive clinical dashboard CSS."""
    st.markdown(
        """
        <style>
        .main .block-container {
            padding-top: 1.5rem;
            padding-bottom: 2.5rem;
            max-width: 1200px;
        }
        .hero-card {
            background: linear-gradient(135deg, #0F4C81 0%, #1B6CA8 100%);
            color: #FFFFFF;
            padding: 1.75rem 2rem;
            border-radius: 12px;
            margin-bottom: 1.25rem;
            box-shadow: 0 4px 14px rgba(15, 76, 129, 0.16);
        }
        .hero-card h1 {
            margin: 0 0 0.4rem 0;
            font-size: 1.9rem;
            font-weight: 700;
            color: #FFFFFF;
        }
        .hero-card p {
            margin: 0;
            font-size: 1rem;
            opacity: 0.92;
            line-height: 1.5;
        }
        .kpi-card {
            background-color: #F8FAFC;
            border: 1px solid #E2E8F0;
            border-left: 4px solid #0F4C81;
            border-radius: 10px;
            padding: 1rem 1.15rem;
            margin-bottom: 0.75rem;
        }
        .kpi-label {
            font-size: 0.8rem;
            font-weight: 600;
            color: #475569;
            text-transform: uppercase;
            letter-spacing: 0.04em;
        }
        .kpi-value {
            font-size: 1.55rem;
            font-weight: 700;
            color: #0F172A;
            margin-top: 0.2rem;
        }
        .kpi-sub {
            font-size: 0.82rem;
            color: #64748B;
            margin-top: 0.15rem;
        }
        .disclaimer-box {
            background-color: #FFFBEB;
            border: 1px solid #FDE68A;
            border-left: 4px solid #D97706;
            border-radius: 8px;
            padding: 0.9rem 1.1rem;
            color: #78350F;
            font-size: 0.9rem;
            margin-top: 1rem;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


def render_kpi_card(label: str, value: str, subtitle: str = "") -> None:
    """Render a clean KPI summary card."""
    sub_html = f'<div class="kpi-sub">{subtitle}</div>' if subtitle else ""
    st.markdown(
        f"""
        <div class="kpi-card">
            <div class="kpi-label">{label}</div>
            <div class="kpi-value">{value}</div>
            {sub_html}
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_disclaimer() -> None:
    """Render the standard medical disclaimer banner."""
    st.markdown(
        f'<div class="disclaimer-box"><strong>Medical Disclaimer:</strong> {MEDICAL_DISCLAIMER}</div>',
        unsafe_allow_html=True,
    )
