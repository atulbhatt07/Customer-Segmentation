"""Executive Overview Dashboard with dynamic KPI cards and distribution charts."""

from __future__ import annotations

import pandas as pd
import plotly.express as px
import streamlit as st

from utils.helpers import (
    SEGMENT_PALETTE,
    apply_plotly_dark_theme,
    format_currency,
    format_number,
    render_kpi_card,
    render_section_header,
)
from utils.validation import get_mapped_col


def render_overview_page() -> None:
    render_section_header(
        "Executive Overview",
        "Live customer intelligence, demographic distributions, and segment performance benchmarks.",
    )

    df_seg: pd.DataFrame | None = st.session_state.get("segmented_df")
    df_clean: pd.DataFrame | None = st.session_state.get("cleaned_df")
    profiles: pd.DataFrame | None = st.session_state.get("segment_profiles")
    mapping = st.session_state.get("column_mapping", {})

    df = df_seg if df_seg is not None else df_clean
    if df is None or df.empty:
        st.info("Upload a dataset or load the synthetic sample dataset from Dataset Management.")
        return

    age_col = get_mapped_col(mapping, "age", df)
    inc_col = get_mapped_col(mapping, "annual_income", df)
    spend_col = get_mapped_col(mapping, "spending_score", df)
    gender_col = get_mapped_col(mapping, "gender", df)
    mon_col = get_mapped_col(mapping, "monetary_value", df)

    total_customers = len(df)
    avg_age = float(df[age_col].mean()) if age_col else None
    avg_income = float(df[inc_col].mean()) if inc_col else None
    avg_spend = float(df[spend_col].mean()) if spend_col else None

    if profiles is not None and not profiles.empty:
        valid_profiles = profiles[profiles["Cluster"] != -1]
        num_segments = len(valid_profiles)
        if "Total Segment Revenue" in valid_profiles.columns:
            top_seg_row = valid_profiles.sort_values("Total Segment Revenue", ascending=False).iloc[0]
            top_sub = f"${top_seg_row['Total Segment Revenue']:,.0f} cumulative value"
        elif "Avg Spending Score" in valid_profiles.columns:
            top_seg_row = valid_profiles.sort_values("Avg Spending Score", ascending=False).iloc[0]
            top_sub = f"{top_seg_row['Avg Spending Score']:.1f} avg spending score"
        else:
            top_seg_row = valid_profiles.iloc[0]
            top_sub = f"{int(top_seg_row['Customers']):,} customers"
        highest_value_seg = str(top_seg_row["Segment"])
    else:
        num_segments = 0
        highest_value_seg = "Pending Clustering"
        top_sub = "Run Clustering to classify"

    # Row 1 & 2 KPI Grid (6 KPI cards)
    r1_c1, r1_c2, r1_c3 = st.columns(3)
    with r1_c1:
        render_kpi_card("Total Customers", f"{total_customers:,}", st.session_state.get("dataset_name", "Active dataset"))
    with r1_c2:
        render_kpi_card("Average Customer Age", format_number(avg_age, 1) + (" yrs" if avg_age else ""), f"Range: {int(df[age_col].min())}–{int(df[age_col].max())} yrs" if age_col else "Map Age column")
    with r1_c3:
        render_kpi_card("Average Annual Income", format_currency(avg_income), f"Median: {format_currency(float(df[inc_col].median()))}" if inc_col else "Map Income column")

    st.markdown("<div style='height:12px'></div>", unsafe_allow_html=True)

    r2_c1, r2_c2, r2_c3 = st.columns(3)
    with r2_c1:
        render_kpi_card("Average Spending Score", format_number(avg_spend, 1) + (" / 100" if avg_spend else ""), "Behavioral propensity index" if spend_col else "Map Spending Score column")
    with r2_c2:
        algo_name = st.session_state.get("clustering_results", {}).get("active_model_name", "Not Run")
        render_kpi_card("Customer Segments", f"{num_segments}", f"Active model: {algo_name}")
    with r2_c3:
        render_kpi_card("Highest Value Segment", highest_value_seg, top_sub)

    st.markdown("<div style='height:18px'></div>", unsafe_allow_html=True)

    # Charts Row 1: Segment Distribution & Gender Distribution
    c_left, c_right = st.columns(2)
    with c_left:
        if profiles is not None and not profiles.empty:
            fig_seg = px.bar(
                profiles,
                x="Customers",
                y="Segment",
                orientation="h",
                text="Share (%)",
                color="Segment",
                color_discrete_sequence=SEGMENT_PALETTE,
            )
            fig_seg.update_traces(texttemplate="%{text}%", textposition="outside")
            apply_plotly_dark_theme(fig_seg, height=360, title="Customer Segment Distribution")
            fig_seg.update_layout(showlegend=False, yaxis={"categoryorder": "total ascending"})
            st.plotly_chart(fig_seg, width="stretch")
        else:
            st.info("Segment distribution will appear once clustering is completed.")

    with c_right:
        if gender_col:
            g_counts = df[gender_col].fillna("Unspecified").value_counts().reset_index()
            g_counts.columns = ["Gender", "Customers"]
            fig_gender = px.pie(
                g_counts,
                names="Gender",
                values="Customers",
                hole=0.58,
                color_discrete_sequence=SEGMENT_PALETTE,
            )
            apply_plotly_dark_theme(fig_gender, height=360, title="Gender Distribution")
            st.plotly_chart(fig_gender, width="stretch")
        elif mon_col:
            fig_mon = px.histogram(df, x=mon_col, nbins=25, color_discrete_sequence=["#22D3EE"])
            apply_plotly_dark_theme(fig_mon, height=360, title=f"Distribution — {mon_col}")
            st.plotly_chart(fig_mon, width="stretch")
        else:
            st.info("Map Gender or Monetary Value to view demographic breakdown.")

    # Charts Row 2: Income Distribution & Spending Score Distribution
    c2_left, c2_right = st.columns(2)
    with c2_left:
        if inc_col:
            fig_inc = px.histogram(
                df,
                x=inc_col,
                nbins=26,
                color="Segment" if "Segment" in df.columns else None,
                color_discrete_sequence=SEGMENT_PALETTE,
                barmode="overlay",
                opacity=0.78,
            )
            apply_plotly_dark_theme(fig_inc, height=360, title=f"Income Distribution ({inc_col})")
            st.plotly_chart(fig_inc, width="stretch")
        else:
            st.info("Map an Annual Income column to display income distribution.")

    with c2_right:
        if spend_col:
            fig_sp = px.histogram(
                df,
                x=spend_col,
                nbins=24,
                color="Segment" if "Segment" in df.columns else None,
                color_discrete_sequence=SEGMENT_PALETTE,
                barmode="overlay",
                opacity=0.78,
            )
            apply_plotly_dark_theme(fig_sp, height=360, title=f"Spending Score Distribution ({spend_col})")
            st.plotly_chart(fig_sp, width="stretch")
        else:
            st.info("Map a Spending Score column to display spending distribution.")

    # Top Customer Insights
    st.markdown("### Key Customer Insights")
    insights: list[str] = []
    if profiles is not None and not profiles.empty:
        largest = profiles.iloc[0]
        insights.append(
            f"Largest customer group is <strong>{largest['Segment']}</strong> with "
            f"<strong>{int(largest['Customers']):,}</strong> customers ({largest['Share (%)']}% of base)."
        )
        if "Avg Income" in profiles.columns and "Avg Spending Score" in profiles.columns:
            top_sp = profiles.sort_values("Avg Spending Score", ascending=False).iloc[0]
            insights.append(
                f"<strong>{top_sp['Segment']}</strong> exhibits the highest engagement with an average spending score of "
                f"<strong>{top_sp['Avg Spending Score']:.1f}/100</strong> and average income of <strong>${top_sp['Avg Income']:,.0f}</strong>."
            )
        if "Avg Recency (Days)" in profiles.columns:
            high_rec = profiles.sort_values("Avg Recency (Days)", ascending=False).iloc[0]
            insights.append(
                f"Highest churn exposure lies in <strong>{high_rec['Segment']}</strong>, averaging "
                f"<strong>{high_rec['Avg Recency (Days)']:.0f} days</strong> since last purchase."
            )
    if inc_col and spend_col:
        corr = float(df[[inc_col, spend_col]].corr().iloc[0, 1])
        insights.append(
            f"Overall linear correlation between <strong>{inc_col}</strong> and <strong>{spend_col}</strong> is "
            f"<strong>r = {corr:.2f}</strong>, underscoring distinct high-income / low-spend opportunities beyond raw income."
        )

    for text in insights:
        st.markdown(f'<div class="insight-item">{text}</div>', unsafe_allow_html=True)
