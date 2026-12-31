"""Shared dark navy + teal UI styling and Plotly helpers (UI helper only)."""

from __future__ import annotations

import plotly.graph_objects as go
import streamlit as st

from src.config import DISCLAIMER

NAVY_BG = "#0A1628"
CARD_BG = "#112240"
TEAL = "#14B8A6"
TEAL_LIGHT = "#2DD4BF"
AMBER = "#F59E0B"
CORAL = "#F43F5E"
TEXT_PRIMARY = "#F1F5F9"
TEXT_MUTED = "#94A3B8"


def apply_theme() -> None:
    """Inject premium dark navy + teal CSS for KPI cards and badges."""
    st.markdown(
        f"""
        <style>
        .stApp {{
            background-color: {NAVY_BG};
            color: {TEXT_PRIMARY};
        }}
        .kpi-card {{
            background: linear-gradient(145deg, {CARD_BG}, #0E1D36);
            border: 1px solid rgba(20, 184, 166, 0.25);
            border-radius: 12px;
            padding: 16px 18px;
            margin-bottom: 10px;
            box-shadow: 0 4px 14px rgba(0, 0, 0, 0.25);
        }}
        .kpi-label {{
            font-size: 0.80rem;
            color: {TEXT_MUTED};
            text-transform: uppercase;
            letter-spacing: 0.05em;
            margin-bottom: 4px;
        }}
        .kpi-value {{
            font-size: 1.65rem;
            font-weight: 700;
            color: {TEXT_PRIMARY};
            line-height: 1.2;
        }}
        .kpi-delta {{
            font-size: 0.78rem;
            color: {TEAL_LIGHT};
            margin-top: 4px;
        }}
        .synth-banner {{
            background: rgba(20, 184, 166, 0.10);
            border-left: 4px solid {TEAL};
            padding: 8px 14px;
            border-radius: 6px;
            font-size: 0.84rem;
            color: {TEXT_PRIMARY};
            margin-bottom: 16px;
        }}
        .badge-approve {{
            display: inline-block;
            background: rgba(20, 184, 166, 0.20);
            color: {TEAL_LIGHT};
            border: 1px solid {TEAL};
            padding: 4px 12px;
            border-radius: 999px;
            font-weight: 700;
        }}
        .badge-review {{
            display: inline-block;
            background: rgba(245, 158, 11, 0.20);
            color: {AMBER};
            border: 1px solid {AMBER};
            padding: 4px 12px;
            border-radius: 999px;
            font-weight: 700;
        }}
        .badge-reject {{
            display: inline-block;
            background: rgba(244, 63, 94, 0.20);
            color: {CORAL};
            border: 1px solid {CORAL};
            padding: 4px 12px;
            border-radius: 999px;
            font-weight: 700;
        }}
        </style>
        """,
        unsafe_allow_html=True,
    )


def render_disclaimer_banner() -> None:
    """Display synthetic data disclaimer at top of every page."""
    st.markdown(f'<div class="synth-banner">{DISCLAIMER}</div>', unsafe_allow_html=True)


def kpi_card(label: str, value: str, delta: str = "") -> None:
    """Render a clean KPI card."""
    delta_html = f'<div class="kpi-delta">{delta}</div>' if delta else ""
    st.markdown(
        f"""
        <div class="kpi-card">
            <div class="kpi-label">{label}</div>
            <div class="kpi-value">{value}</div>
            {delta_html}
        </div>
        """,
        unsafe_allow_html=True,
    )


def style_plotly(fig: go.Figure, height: int = 360) -> go.Figure:
    """Apply consistent dark navy + teal layout to Plotly figures."""
    fig.update_layout(
        template="plotly_dark",
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(17,34,64,0.55)",
        font=dict(color=TEXT_PRIMARY),
        height=height,
        margin=dict(l=20, r=20, t=42, b=20),
    )
    return fig
