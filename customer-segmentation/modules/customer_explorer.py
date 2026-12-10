"""Customer Explorer (search/filter/export) and Individual Customer Segment Predictor."""

from __future__ import annotations

import pandas as pd
import streamlit as st

from modules.marketing import build_marketing_playbook
from utils.helpers import render_kpi_card, render_section_header
from utils.validation import get_mapped_col


def render_explorer_page() -> None:
    render_section_header(
        "Customer Explorer",
        "Search individual customer profiles, filter by behavioral thresholds, and export targeted lists.",
    )

    df_seg: pd.DataFrame | None = st.session_state.get("segmented_df")
    if df_seg is None or df_seg.empty:
        st.warning("No segmented dataset available. Apply a clustering model first.")
        return

    mapping = st.session_state.get("column_mapping", {})
    id_col = get_mapped_col(mapping, "customer_id", df_seg)
    age_col = get_mapped_col(mapping, "age", df_seg)
    inc_col = get_mapped_col(mapping, "annual_income", df_seg)
    spend_col = get_mapped_col(mapping, "spending_score", df_seg)

    f1, f2, f3 = st.columns(3)
    with f1:
        search_id = st.text_input("Search by Customer ID", placeholder="e.g. CUST-1004")
    with f2:
        all_segs = sorted(df_seg["Segment"].dropna().unique().tolist())
        selected_segs = st.multiselect("Filter by Segment", options=all_segs, default=all_segs)
    with f3:
        max_rows = st.selectbox("Rows per view", [25, 50, 100, 250], index=1)

    r1, r2, r3 = st.columns(3)
    filtered = df_seg[df_seg["Segment"].isin(selected_segs)].copy()

    with r1:
        if age_col and pd.api.types.is_numeric_dtype(df_seg[age_col]):
            min_a, max_a = int(df_seg[age_col].min()), int(df_seg[age_col].max())
            if min_a < max_a:
                age_range = st.slider("Age range", min_a, max_a, (min_a, max_a))
                filtered = filtered[(filtered[age_col] >= age_range[0]) & (filtered[age_col] <= age_range[1])]

    with r2:
        if inc_col and pd.api.types.is_numeric_dtype(df_seg[inc_col]):
            min_i, max_i = float(df_seg[inc_col].min()), float(df_seg[inc_col].max())
            if min_i < max_i:
                inc_range = st.slider("Annual Income range", min_i, max_i, (min_i, max_i))
                filtered = filtered[(filtered[inc_col] >= inc_range[0]) & (filtered[inc_col] <= inc_range[1])]

    with r3:
        if spend_col and pd.api.types.is_numeric_dtype(df_seg[spend_col]):
            min_s, max_s = float(df_seg[spend_col].min()), float(df_seg[spend_col].max())
            if min_s < max_s:
                sp_range = st.slider("Spending Score range", min_s, max_s, (min_s, max_s))
                filtered = filtered[(filtered[spend_col] >= sp_range[0]) & (filtered[spend_col] <= sp_range[1])]

    if search_id.strip():
        q = search_id.strip().lower()
        if id_col:
            filtered = filtered[filtered[id_col].astype(str).str.lower().str.contains(q, na=False)]
        else:
            mask = filtered.astype(str).apply(lambda col: col.str.lower().str.contains(q, na=False)).any(axis=1)
            filtered = filtered[mask]

    k1, k2, k3 = st.columns(3)
    with k1:
        render_kpi_card("Matching Customers", f"{len(filtered):,}", f"Out of {len(df_seg):,} total")
    with k2:
        avg_inc = f"${filtered[inc_col].mean():,.0f}" if inc_col and not filtered.empty else "N/A"
        render_kpi_card("Filtered Avg Income", avg_inc)
    with k3:
        avg_sp = f"{filtered[spend_col].mean():.1f}" if spend_col and not filtered.empty else "N/A"
        render_kpi_card("Filtered Avg Spend Score", avg_sp)

    st.dataframe(filtered.head(max_rows), width="stretch", height=400)

    csv_out = filtered.to_csv(index=False).encode("utf-8")
    st.download_button(
        label="Download Filtered Customers (CSV)",
        data=csv_out,
        file_name="filtered_customer_segments.csv",
        mime="text/csv",
        type="primary",
    )


def render_prediction_page() -> None:
    render_section_header(
        "Individual Customer Segment Prediction",
        "Predict the segment for a prospective or newly acquired customer using the exact persisted preprocessing pipeline.",
    )

    bundle = st.session_state.get("model_bundle")
    df_clean: pd.DataFrame | None = st.session_state.get("cleaned_df")
    profiles: pd.DataFrame | None = st.session_state.get("segment_profiles")
    df_seg: pd.DataFrame | None = st.session_state.get("segmented_df")

    if bundle is None or df_clean is None:
        st.warning("No trained model bundle found. Train and apply a clustering model first.")
        return

    numeric_cols: list[str] = bundle["numeric_cols"]
    categorical_cols: list[str] = bundle["categorical_cols"]
    defaults: dict = bundle["feature_defaults"]
    mapping = bundle.get("column_mapping", {})

    st.caption(
        f"Active Pipeline: {bundle['algorithm']}  |  Trained features: {', '.join(numeric_cols + categorical_cols)}"
    )

    with st.form("individual_prediction_form"):
        inputs: dict[str, object] = {}
        all_cols = numeric_cols + categorical_cols
        grid = st.columns(2)

        for idx, col in enumerate(all_cols):
            with grid[idx % 2]:
                if col in numeric_cols:
                    series = df_clean[col].dropna()
                    min_v = float(series.min()) if not series.empty else 0.0
                    max_v = float(series.max()) if not series.empty else 1000.0
                    def_v = float(defaults.get(col, series.median() if not series.empty else 0.0))
                    # Allow slightly wider range for new unseen customer values
                    inputs[col] = st.number_input(
                        col,
                        min_value=min(0.0, min_v),
                        max_value=max(max_v * 2.0, def_v + 10.0),
                        value=def_v,
                    )
                else:
                    choices = sorted(df_clean[col].dropna().astype(str).unique().tolist())
                    if not choices:
                        choices = ["Unknown"]
                    inputs[col] = st.selectbox(col, options=choices)

        submitted = st.form_submit_button("Predict Customer Segment", type="primary")

    if submitted:
        input_df = pd.DataFrame([inputs])
        try:
            X_new = bundle["pipeline"].transform(input_df[numeric_cols + categorical_cols])
            pred_cluster = int(bundle["model"].predict(X_new)[0])
        except Exception as exc:
            st.error(f"Prediction failed: {exc}")
            return

        segment_name = bundle["cluster_to_segment"].get(pred_cluster, f"Cluster {pred_cluster}")

        st.markdown("---")
        c1, c2, c3 = st.columns(3)
        with c1:
            render_kpi_card("Predicted Cluster", f"Cluster {pred_cluster}", bundle["algorithm"])
        with c2:
            render_kpi_card("Assigned Segment", segment_name, "Behavioral Classification")
        with c3:
            seg_size = "N/A"
            if profiles is not None:
                m = profiles[profiles["Segment"] == segment_name]
                if not m.empty:
                    seg_size = f"{int(m.iloc[0]['Customers']):,} peers ({m.iloc[0]['Share (%)']}%)"
            render_kpi_card("Peer Group Size", seg_size)

        if profiles is not None and df_seg is not None:
            playbooks = build_marketing_playbook(profiles, df_seg, mapping)
            matched = next((p for p in playbooks if p["segment"] == segment_name), None)
            if matched:
                col_a, col_b = st.columns(2)
                with col_a:
                    st.markdown('<div class="surface-panel">', unsafe_allow_html=True)
                    st.markdown("**Segment Characteristics**")
                    for item in matched["measured_behavior"]:
                        st.markdown(f"- {item}")
                    st.markdown("</div>", unsafe_allow_html=True)
                with col_b:
                    st.markdown('<div class="surface-panel">', unsafe_allow_html=True)
                    st.markdown(f"**Recommended Marketing Actions ({matched['objective']})**")
                    for tactic in matched["recommended_tactics"]:
                        st.markdown(f"- {tactic}")
                    st.markdown("</div>", unsafe_allow_html=True)
