"""Interactive 2D, 3D, PCA, and comparative customer segment visualizations."""

from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st
from sklearn.decomposition import PCA

from utils.helpers import SEGMENT_PALETTE, apply_plotly_dark_theme, render_kpi_card, render_section_header
from utils.validation import detect_column_types, get_mapped_col


def render_visualization_page() -> None:
    render_section_header(
        "Segment Visualization",
        "Explore 2D/3D cluster geometry, PCA projections, segment KPI comparisons, and drill-down member lists.",
    )

    df_seg: pd.DataFrame | None = st.session_state.get("segmented_df")
    profiles: pd.DataFrame | None = st.session_state.get("segment_profiles")
    X: np.ndarray | None = st.session_state.get("processed_features")
    mapping = st.session_state.get("column_mapping", {})

    if df_seg is None or profiles is None:
        st.warning("No segmented dataset found. Train and apply a clustering model first.")
        return

    numeric_cols, _, _ = detect_column_types(df_seg)
    numeric_cols = [c for c in numeric_cols if c != "Cluster"]

    inc_col = get_mapped_col(mapping, "annual_income", df_seg) or numeric_cols[0]
    spend_col = get_mapped_col(mapping, "spending_score", df_seg) or numeric_cols[min(1, len(numeric_cols) - 1)]
    age_col = get_mapped_col(mapping, "age", df_seg) or numeric_cols[min(2, len(numeric_cols) - 1)]

    # Segment summary table
    st.markdown("**Segment Profile Matrix**")
    st.dataframe(profiles, width="stretch", hide_index=True)

    tab_2d, tab_3d, tab_pca, tab_comp, tab_drill = st.tabs(
        ["2D Cluster Scatter", "3D Segmentation", "PCA Projection", "Segment Comparison", "Segment Drilldown"]
    )

    with tab_2d:
        sc1, sc2 = st.columns(2)
        with sc1:
            x_axis = st.selectbox(
                "X-axis",
                options=numeric_cols,
                index=numeric_cols.index(inc_col) if inc_col in numeric_cols else 0,
                key="viz_2d_x",
            )
        with sc2:
            y_axis = st.selectbox(
                "Y-axis",
                options=numeric_cols,
                index=numeric_cols.index(spend_col) if spend_col in numeric_cols else min(1, len(numeric_cols) - 1),
                key="viz_2d_y",
            )

        fig_2d = px.scatter(
            df_seg,
            x=x_axis,
            y=y_axis,
            color="Segment",
            hover_data=[c for c in [get_mapped_col(mapping, "customer_id", df_seg), age_col] if c],
            color_discrete_sequence=SEGMENT_PALETTE,
            opacity=0.85,
        )
        fig_2d.update_traces(marker={"size": 8, "line": {"width": 0.5, "color": "#090B10"}})
        apply_plotly_dark_theme(fig_2d, height=480, title=f"2D Segment Scatter — {x_axis} vs {y_axis}")
        st.plotly_chart(fig_2d, width="stretch")

    with tab_3d:
        if len(numeric_cols) < 3:
            st.info("At least 3 numeric columns are required for 3D segmentation plots.")
        else:
            c3d_1, c3d_2, c3d_3 = st.columns(3)
            with c3d_1:
                x3 = st.selectbox("X-axis (3D)", numeric_cols, index=numeric_cols.index(inc_col) if inc_col in numeric_cols else 0)
            with c3d_2:
                y3 = st.selectbox("Y-axis (3D)", numeric_cols, index=numeric_cols.index(spend_col) if spend_col in numeric_cols else 1)
            with c3d_3:
                z3 = st.selectbox("Z-axis (3D)", numeric_cols, index=numeric_cols.index(age_col) if age_col in numeric_cols else 2)

            fig_3d = px.scatter_3d(
                df_seg,
                x=x3,
                y=y3,
                z=z3,
                color="Segment",
                color_discrete_sequence=SEGMENT_PALETTE,
                opacity=0.85,
            )
            fig_3d.update_traces(marker={"size": 4.5})
            fig_3d.update_layout(
                height=560,
                paper_bgcolor="#11141D",
                font={"color": "#CBD5E1"},
                title={"text": f"3D Customer Space — {x3}, {y3}, {z3}", "font": {"color": "#F8FAFC"}},
                scene={
                    "xaxis": {"backgroundcolor": "#0D1017", "gridcolor": "#1F2637"},
                    "yaxis": {"backgroundcolor": "#0D1017", "gridcolor": "#1F2637"},
                    "zaxis": {"backgroundcolor": "#0D1017", "gridcolor": "#1F2637"},
                },
            )
            st.plotly_chart(fig_3d, width="stretch")

    with tab_pca:
        if X is not None and X.shape[1] >= 2:
            pca = PCA(n_components=2, random_state=42)
            coords = pca.fit_transform(X)
            var_ratio = pca.explained_variance_ratio_ * 100.0
            pca_df = pd.DataFrame(
                {
                    "PC1": coords[:, 0],
                    "PC2": coords[:, 1],
                    "Segment": df_seg["Segment"].values,
                }
            )
            fig_pca = px.scatter(
                pca_df,
                x="PC1",
                y="PC2",
                color="Segment",
                color_discrete_sequence=SEGMENT_PALETTE,
                opacity=0.85,
            )
            fig_pca.update_traces(marker={"size": 8})
            apply_plotly_dark_theme(
                fig_pca,
                height=470,
                title=f"PCA Cluster Projection (PC1: {var_ratio[0]:.1f}% · PC2: {var_ratio[1]:.1f}% variance)",
            )
            st.plotly_chart(fig_pca, width="stretch")
        else:
            st.info("PCA projection requires the preprocessed feature matrix (at least 2 features).")

    with tab_comp:
        c_left, c_right = st.columns(2)
        with c_left:
            fig_dist = px.bar(
                profiles,
                x="Segment",
                y="Customers",
                text="Share (%)",
                color="Segment",
                color_discrete_sequence=SEGMENT_PALETTE,
            )
            fig_dist.update_traces(texttemplate="%{text}%", textposition="outside")
            apply_plotly_dark_theme(fig_dist, height=400, title="Segment Headcount & Share")
            fig_dist.update_layout(showlegend=False)
            st.plotly_chart(fig_dist, width="stretch")

        with c_right:
            metric_cols = [c for c in profiles.columns if c.startswith("Avg ")]
            if metric_cols:
                chosen_metric = st.selectbox("Compare KPI across segments", options=metric_cols)
                fig_kpi = px.bar(
                    profiles,
                    x="Segment",
                    y=chosen_metric,
                    color="Segment",
                    color_discrete_sequence=SEGMENT_PALETTE,
                    text_auto=".1f",
                )
                apply_plotly_dark_theme(fig_kpi, height=350, title=f"Segment Comparison — {chosen_metric}")
                fig_kpi.update_layout(showlegend=False)
                st.plotly_chart(fig_kpi, width="stretch")

    with tab_drill:
        selected_seg = st.selectbox("Select segment to inspect", options=list(profiles["Segment"]))
        seg_subset = df_seg[df_seg["Segment"] == selected_seg]
        seg_row = profiles[profiles["Segment"] == selected_seg].iloc[0]

        d1, d2, d3, d4 = st.columns(4)
        with d1:
            render_kpi_card("Segment Size", f"{int(seg_row['Customers']):,}", f"{seg_row['Share (%)']}% of base")
        with d2:
            inc_v = f"${seg_row['Avg Income']:,.0f}" if "Avg Income" in seg_row else "N/A"
            render_kpi_card("Avg Income", inc_v)
        with d3:
            sp_v = f"{seg_row['Avg Spending Score']:.1f}" if "Avg Spending Score" in seg_row else "N/A"
            render_kpi_card("Avg Spending Score", sp_v)
        with d4:
            fq_v = f"{seg_row['Avg Purchase Frequency']:.1f}" if "Avg Purchase Frequency" in seg_row else "N/A"
            render_kpi_card("Avg Frequency", fq_v)

        st.dataframe(seg_subset, width="stretch", height=340)
