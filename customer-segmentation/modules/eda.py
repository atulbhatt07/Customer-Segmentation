"""Exploratory Data Analysis (Univariate, Bivariate, and Multivariate) with automated insights."""

from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.figure_factory as ff
import plotly.graph_objects as go
import streamlit as st
from scipy import stats

from utils.helpers import SEGMENT_PALETTE, apply_plotly_dark_theme, render_section_header
from utils.validation import detect_column_types, get_mapped_col


def _generate_univariate_insight(series: pd.Series, col_name: str) -> str:
    clean = series.dropna()
    if clean.empty:
        return f"'{col_name}' contains only missing values."
    mean_val = float(clean.mean())
    median_val = float(clean.median())
    std_val = float(clean.std())
    skew = float(stats.skew(clean)) if len(clean) > 2 and std_val > 0 else 0.0
    skew_desc = (
        "right-skewed (upper tail extends higher)"
        if skew > 0.5
        else ("left-skewed (lower tail extends lower)" if skew < -0.5 else "approximately symmetric")
    )
    return (
        f"<strong>{col_name}</strong> averages <strong>{mean_val:,.2f}</strong> "
        f"(median {median_val:,.2f}, std {std_val:,.2f}) and is {skew_desc} (skewness {skew:.2f})."
    )


def render_eda_page() -> None:
    render_section_header(
        "Exploratory Data Analysis",
        "Inspect distributions, pairwise relationships, correlations, and automated statistical insights.",
    )

    df: pd.DataFrame | None = st.session_state.get("cleaned_df")
    if df is None or df.empty:
        st.warning("No dataset loaded.")
        return

    mapping = st.session_state.get("column_mapping", {})
    numeric_cols, categorical_cols, _ = detect_column_types(df)

    if not numeric_cols:
        st.error("At least one numeric column is required for EDA.")
        return

    tab_uni, tab_bi, tab_multi = st.tabs(
        ["Univariate Analysis", "Bivariate Analysis", "Multivariate Analysis"]
    )

    # 1. Univariate Analysis
    with tab_uni:
        c1, c2 = st.columns([1.2, 1.0])
        with c1:
            selected_num = st.selectbox("Select numeric feature", options=numeric_cols, key="eda_uni_num")
            nbins = st.slider("Histogram bins", min_value=10, max_value=60, value=25)

            fig_hist = px.histogram(
                df,
                x=selected_num,
                nbins=nbins,
                marginal="box",
                color_discrete_sequence=["#6366F1"],
                opacity=0.88,
            )
            apply_plotly_dark_theme(fig_hist, height=420, title=f"Distribution & Box Plot — {selected_num}")
            st.plotly_chart(fig_hist, width="stretch")

            st.markdown(
                f'<div class="insight-item">{_generate_univariate_insight(df[selected_num], selected_num)}</div>',
                unsafe_allow_html=True,
            )

        with c2:
            if categorical_cols:
                selected_cat = st.selectbox("Select categorical feature", options=categorical_cols, key="eda_uni_cat")
                counts = df[selected_cat].fillna("Missing").value_counts().reset_index()
                counts.columns = [selected_cat, "Count"]
                counts["Share (%)"] = (counts["Count"] / len(df) * 100.0).round(1)

                fig_bar = px.bar(
                    counts,
                    x=selected_cat,
                    y="Count",
                    text="Share (%)",
                    color=selected_cat,
                    color_discrete_sequence=SEGMENT_PALETTE,
                )
                fig_bar.update_traces(texttemplate="%{text}%", textposition="outside")
                apply_plotly_dark_theme(fig_bar, height=420, title=f"Frequency Breakdown — {selected_cat}")
                fig_bar.update_layout(showlegend=False)
                st.plotly_chart(fig_bar, width="stretch")

                top_row = counts.iloc[0]
                st.markdown(
                    f'<div class="insight-item"><strong>{top_row[selected_cat]}</strong> is the most common '
                    f'{selected_cat} value, representing <strong>{top_row["Share (%)"]:.1f}%</strong> ({int(top_row["Count"]):,} customers).</div>',
                    unsafe_allow_html=True,
                )
            else:
                st.info("No categorical columns available for count-plot analysis.")

    # 2. Bivariate Analysis
    with tab_bi:
        if len(numeric_cols) < 2:
            st.info("Need at least 2 numeric features for bivariate analysis.")
        else:
            income_col = get_mapped_col(mapping, "annual_income", df) or numeric_cols[0]
            spend_col = get_mapped_col(mapping, "spending_score", df) or numeric_cols[min(1, len(numeric_cols) - 1)]

            bc1, bc2, bc3 = st.columns(3)
            with bc1:
                x_col = st.selectbox(
                    "X-axis feature",
                    options=numeric_cols,
                    index=numeric_cols.index(income_col) if income_col in numeric_cols else 0,
                )
            with bc2:
                y_col = st.selectbox(
                    "Y-axis feature",
                    options=numeric_cols,
                    index=numeric_cols.index(spend_col) if spend_col in numeric_cols else min(1, len(numeric_cols) - 1),
                )
            with bc3:
                color_options = ["None"] + categorical_cols
                color_choice = st.selectbox("Color grouping", options=color_options)

            color_arg = None if color_choice == "None" else color_choice
            fig_scatter = px.scatter(
                df,
                x=x_col,
                y=y_col,
                color=color_arg,
                color_discrete_sequence=SEGMENT_PALETTE,
                opacity=0.8,
            )
            apply_plotly_dark_theme(fig_scatter, height=440, title=f"{x_col} vs {y_col}")
            st.plotly_chart(fig_scatter, width="stretch")

            valid_pair = df[[x_col, y_col]].dropna()
            if len(valid_pair) > 2 and x_col != y_col:
                r_val, p_val = stats.pearsonr(valid_pair[x_col], valid_pair[y_col])
                strength = "strong" if abs(r_val) >= 0.6 else ("moderate" if abs(r_val) >= 0.3 else "weak")
                direction = "positive" if r_val >= 0 else "negative"
                sig_note = "statistically significant (p < 0.05)" if p_val < 0.05 else "not statistically significant"
                st.markdown(
                    f'<div class="insight-item">Pearson correlation between <strong>{x_col}</strong> and '
                    f'<strong>{y_col}</strong> is <strong>r = {r_val:.3f}</strong> ({strength} {direction} linear association, '
                    f'{sig_note}, p = {p_val:.4g}).</div>',
                    unsafe_allow_html=True,
                )

    # 3. Multivariate Analysis
    with tab_multi:
        if len(numeric_cols) < 2:
            st.info("Need at least 2 numeric features for correlation matrix.")
        else:
            corr_df = df[numeric_cols].corr(numeric_only=True).round(2)
            fig_heat = go.Figure(
                data=go.Heatmap(
                    z=corr_df.values,
                    x=list(corr_df.columns),
                    y=list(corr_df.index),
                    colorscale=[
                        [0.0, "#F43F5E"],
                        [0.5, "#11141D"],
                        [1.0, "#6366F1"],
                    ],
                    zmin=-1,
                    zmax=1,
                    text=corr_df.values,
                    texttemplate="%{text:.2f}",
                    textfont={"size": 11, "color": "#F8FAFC"},
                )
            )
            apply_plotly_dark_theme(fig_heat, height=460, title="Correlation Matrix Heatmap")
            st.plotly_chart(fig_heat, width="stretch")

            # Top correlation pair insight
            corr_abs = corr_df.abs().where(np.triu(np.ones(corr_df.shape), k=1).astype(bool))
            stacked = corr_abs.stack()
            if not stacked.empty:
                top_pair = stacked.idxmax()
                top_val = float(corr_df.loc[top_pair[0], top_pair[1]])
                st.markdown(
                    f'<div class="insight-item">Strongest numeric feature relationship is between '
                    f'<strong>{top_pair[0]}</strong> and <strong>{top_pair[1]}</strong> (r = {top_val:.2f}).</div>',
                    unsafe_allow_html=True,
                )

            pair_features = st.multiselect(
                "Select up to 4 features for interactive Scatter Matrix",
                options=numeric_cols,
                default=numeric_cols[: min(4, len(numeric_cols))],
            )
            if len(pair_features) >= 2:
                fig_splom = px.scatter_matrix(
                    df,
                    dimensions=pair_features[:4],
                    color=categorical_cols[0] if categorical_cols else None,
                    color_discrete_sequence=SEGMENT_PALETTE,
                    opacity=0.65,
                )
                fig_splom.update_traces(diagonal_visible=False, marker={"size": 4})
                apply_plotly_dark_theme(fig_splom, height=580, title="Multivariate Scatter Matrix")
                st.plotly_chart(fig_splom, width="stretch")
