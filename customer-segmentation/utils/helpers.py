"""Shared styling, color tokens, formatting, and Plotly layout utilities."""

from __future__ import annotations

from typing import Any

import plotly.graph_objects as go
import streamlit as st


SEGMENT_PALETTE = [
    "#6366F1",  # Indigo
    "#22D3EE",  # Cyan
    "#10B981",  # Emerald
    "#F59E0B",  # Amber
    "#F43F5E",  # Rose
    "#A855F7",  # Violet
    "#38BDF8",  # Sky
    "#FB923C",  # Orange
]

SURFACE_BG = "#090B10"
CARD_BG = "#11141D"
ELEVATED_BG = "#161B26"
BORDER_COLOR = "#1F2637"
TEXT_PRIMARY = "#F1F5F9"
TEXT_MUTED = "#94A3B8"


def inject_custom_css() -> None:
    """Apply premium dark-mode SaaS styling inspired by Linear, Stripe, and Datadog."""
    st.markdown(
        """
        <style>
        @import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700&family=JetBrains+Mono:wght@400;500;600&family=Plus+Jakarta+Sans:wght@500;600;700&display=swap');

        :root {
            --bg-canvas: #090B10;
            --bg-card: #11141D;
            --bg-elevated: #161B26;
            --border-subtle: #1F2637;
            --text-primary: #F1F5F9;
            --text-muted: #94A3B8;
            --accent-primary: #6366F1;
            --accent-cyan: #22D3EE;
        }

        html, body, [class*="css"] {
            font-family: 'DM Sans', -apple-system, BlinkMacSystemFont, sans-serif;
            color: var(--text-primary);
        }

        h1, h2, h3, h4 {
            font-family: 'Plus Jakarta Sans', -apple-system, BlinkMacSystemFont, sans-serif;
            letter-spacing: -0.02em;
            color: #F8FAFC;
        }

        .stApp {
            background-color: var(--bg-canvas);
        }

        section[data-testid="stSidebar"] {
            background-color: #0D1017;
            border-right: 1px solid var(--border-subtle);
        }

        section[data-testid="stSidebar"] .stRadio label {
            padding: 6px 10px;
            border-radius: 8px;
            transition: background-color 150ms ease;
        }

        .block-container {
            padding-top: 1.75rem;
            padding-bottom: 3rem;
            max-width: 1400px;
        }

        .kpi-card {
            background: var(--bg-card);
            border: 1px solid var(--border-subtle);
            border-radius: 12px;
            padding: 18px 20px;
            transition: border-color 150ms ease;
        }

        .kpi-card:hover {
            border-color: #334155;
        }

        .kpi-label {
            font-size: 0.78rem;
            font-weight: 500;
            color: var(--text-muted);
            margin-bottom: 8px;
            letter-spacing: 0.01em;
        }

        .kpi-value {
            font-family: 'Plus Jakarta Sans', sans-serif;
            font-variant-numeric: tabular-nums;
            font-size: 1.65rem;
            font-weight: 700;
            color: #F8FAFC;
            line-height: 1.2;
        }

        .kpi-sub {
            font-size: 0.76rem;
            color: #64748B;
            margin-top: 6px;
            font-variant-numeric: tabular-nums;
        }

        .section-header {
            border-bottom: 1px solid var(--border-subtle);
            padding-bottom: 14px;
            margin-bottom: 22px;
        }

        .section-title {
            font-family: 'Plus Jakarta Sans', sans-serif;
            font-size: 1.55rem;
            font-weight: 700;
            color: #F8FAFC;
            margin: 0;
        }

        .section-subtitle {
            font-size: 0.92rem;
            color: var(--text-muted);
            margin-top: 4px;
        }

        .surface-panel {
            background: var(--bg-card);
            border: 1px solid var(--border-subtle);
            border-radius: 12px;
            padding: 20px;
            margin-bottom: 16px;
        }

        .insight-item {
            background: #131722;
            border: 1px solid var(--border-subtle);
            border-radius: 10px;
            padding: 14px 16px;
            margin-bottom: 10px;
            font-size: 0.9rem;
            line-height: 1.55;
            color: #CBD5E1;
        }

        .mono-num {
            font-family: 'JetBrains Mono', monospace;
            font-variant-numeric: tabular-nums;
        }

        div[data-testid="stDataFrame"] {
            border: 1px solid var(--border-subtle);
            border-radius: 10px;
            overflow: hidden;
        }

        .stButton > button {
            border-radius: 8px;
            font-weight: 500;
            border: 1px solid #2D3748;
            transition: all 150ms ease;
        }

        .stButton > button[kind="primary"] {
            background-color: #6366F1;
            border-color: #6366F1;
            color: #FFFFFF;
        }

        .stButton > button[kind="primary"]:hover {
            background-color: #4F46E5;
            border-color: #4F46E5;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


def render_section_header(title: str, subtitle: str) -> None:
    st.markdown(
        f"""
        <div class="section-header">
            <div class="section-title">{title}</div>
            <div class="section-subtitle">{subtitle}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_kpi_card(label: str, value: str, subtext: str = "") -> None:
    sub_html = f'<div class="kpi-sub">{subtext}</div>' if subtext else ""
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


def apply_plotly_dark_theme(fig: go.Figure, height: int = 400, title: str | None = None) -> go.Figure:
    """Apply consistent dark SaaS styling to any Plotly figure."""
    layout_kwargs: dict[str, Any] = {
        "height": height,
        "paper_bgcolor": CARD_BG,
        "plot_bgcolor": CARD_BG,
        "font": {"family": "DM Sans, sans-serif", "color": "#CBD5E1", "size": 12},
        "margin": {"l": 44, "r": 24, "t": 48 if title else 28, "b": 44},
        "hoverlabel": {
            "bgcolor": "#1E293B",
            "bordercolor": "#334155",
            "font": {"color": "#F8FAFC", "family": "DM Sans, sans-serif", "size": 12},
        },
        "legend": {
            "bgcolor": "rgba(17, 20, 29, 0.75)",
            "bordercolor": BORDER_COLOR,
            "borderwidth": 1,
            "font": {"size": 11, "color": "#CBD5E1"},
        },
    }
    if title:
        layout_kwargs["title"] = {
            "text": title,
            "font": {"family": "Plus Jakarta Sans, sans-serif", "size": 15, "color": "#F8FAFC"},
            "x": 0.02,
        }

    fig.update_layout(**layout_kwargs)
    fig.update_xaxes(
        gridcolor="#1B2232",
        zerolinecolor="#273145",
        linecolor="#273145",
        tickfont={"color": "#94A3B8"},
    )
    fig.update_yaxes(
        gridcolor="#1B2232",
        zerolinecolor="#273145",
        linecolor="#273145",
        tickfont={"color": "#94A3B8"},
    )
    return fig


def format_currency(value: float | int | None) -> str:
    if value is None:
        return "N/A"
    return f"${value:,.0f}"


def format_number(value: float | int | None, decimals: int = 1) -> str:
    if value is None:
        return "N/A"
    if decimals == 0:
        return f"{value:,.0f}"
    return f"{value:,.{decimals}f}"
