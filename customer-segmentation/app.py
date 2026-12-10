"""Customer Segmentation for Targeted Marketing — Streamlit Entry Point."""

from __future__ import annotations

from datetime import datetime, timezone

import numpy as np
import streamlit as st

from modules.clustering import (
    MODEL_PATH,
    _ensure_predictable_classifier,
    compute_elbow_and_silhouette,
    render_clustering_page,
    run_all_clustering_models,
    save_model_bundle,
)
from modules.customer_explorer import render_explorer_page, render_prediction_page
from modules.eda import render_eda_page
from modules.marketing import render_marketing_page
from modules.overview import render_overview_page
from modules.preprocessing import build_and_fit_pipeline, render_preprocessing_page, treat_outliers
from modules.report import render_report_page
from modules.segmentation import assign_behavior_segment_names
from modules.upload import load_sample_dataset, render_upload_page
from modules.visualization import render_visualization_page
from utils.helpers import inject_custom_css
from utils.validation import auto_map_columns, detect_column_types


def bootstrap_initial_session() -> None:
    """Load synthetic sample data and fit a clean default pipeline on first run."""
    if st.session_state.get("_bootstrapped"):
        return

    df_sample = load_sample_dataset()
    mapping = auto_map_columns(df_sample)
    numeric_cols, _, _ = detect_column_types(df_sample)
    selected_numeric = [
        c
        for c in ["Annual Income", "Spending Score", "Purchase Frequency", "Recency", "Monetary Value", "Age"]
        if c in numeric_cols
    ]
    if len(selected_numeric) < 2:
        selected_numeric = numeric_cols[: min(5, len(numeric_cols))]

    working, outlier_affected = treat_outliers(df_sample, selected_numeric, "Cap via IQR (Winsorize)")
    preprocessor, matrix, feature_names = build_and_fit_pipeline(
        working,
        numeric_cols=selected_numeric,
        categorical_cols=[],
        numeric_impute="median",
        scaler_name="StandardScaler",
    )

    elbow = compute_elbow_and_silhouette(matrix, k_min=2, k_max=8)
    best_k = int(elbow["k"][int(np.argmax(elbow["silhouette"]))])
    results = run_all_clustering_models(
        X=matrix,
        k_kmeans=best_k,
        k_hier=best_k,
        linkage_method="ward",
        dbscan_eps=1.1,
        dbscan_min_samples=8,
    )
    results["elbow"] = elbow
    results["k_kmeans"] = best_k
    results["linkage_method"] = "ward"
    active_name = "K-Means"
    results["active_model_name"] = active_name

    labels = results["models"][active_name]["labels"]
    segmented_df, cluster_to_seg, profiles_df = assign_behavior_segment_names(working, labels, mapping)
    predictor = _ensure_predictable_classifier(matrix, labels, results["models"][active_name]["estimator"], active_name)
    defaults = {col: float(working[col].median()) for col in selected_numeric}

    bundle = {
        "algorithm": active_name,
        "pipeline": preprocessor,
        "model": predictor,
        "numeric_cols": selected_numeric,
        "categorical_cols": [],
        "cluster_to_segment": cluster_to_seg,
        "segment_profiles": profiles_df.to_dict(orient="records"),
        "column_mapping": mapping,
        "feature_defaults": defaults,
        "trained_at": datetime.now(timezone.utc).isoformat(),
    }
    if not MODEL_PATH.exists():
        save_model_bundle(bundle)

    st.session_state["raw_df"] = df_sample
    st.session_state["cleaned_df"] = working
    st.session_state["dataset_name"] = "sample_customers.csv (Synthetic)"
    st.session_state["is_sample_dataset"] = True
    st.session_state["column_mapping"] = mapping
    st.session_state["preprocessing_pipeline"] = preprocessor
    st.session_state["processed_features"] = matrix
    st.session_state["feature_names_out"] = feature_names
    st.session_state["preprocessing_config"] = {
        "numeric_cols": selected_numeric,
        "categorical_cols": [],
        "numeric_impute": "median",
        "outlier_strategy": "Cap via IQR (Winsorize)",
        "scaler": "StandardScaler",
        "removed_dups": 0,
        "outlier_affected": outlier_affected,
    }
    st.session_state["clustering_results"] = results
    st.session_state["segmented_df"] = segmented_df
    st.session_state["cluster_to_segment"] = cluster_to_seg
    st.session_state["segment_profiles"] = profiles_df
    st.session_state["model_bundle"] = bundle
    st.session_state["_bootstrapped"] = True


def main() -> None:
    st.set_page_config(
        page_title="Customer Segmentation for Targeted Marketing",
        layout="wide",
        initial_sidebar_state="expanded",
    )
    inject_custom_css()
    bootstrap_initial_session()

    with st.sidebar:
        st.markdown("## Customer Segmentation")
        st.caption("Targeted Marketing Analytics")
        st.markdown("---")

        nav_pages = [
            "Overview",
            "Dataset Management",
            "Exploratory Data Analysis",
            "Data Preprocessing",
            "Clustering & Evaluation",
            "Segment Visualization",
            "Targeted Marketing",
            "Customer Explorer",
            "Individual Prediction",
            "Reports & Export",
        ]
        selected_page = st.radio("Navigation", options=nav_pages, label_visibility="collapsed")

        st.markdown("---")
        active_ds = st.session_state.get("dataset_name", "None")
        df_active = st.session_state.get("cleaned_df")
        row_info = f"{len(df_active):,} records" if df_active is not None else "0 records"
        active_model = st.session_state.get("clustering_results", {}).get("active_model_name", "Pending")
        st.caption(f"Dataset: {active_ds}")
        st.caption(f"Scope: {row_info} · Model: {active_model}")

    routes = {
        "Overview": render_overview_page,
        "Dataset Management": render_upload_page,
        "Exploratory Data Analysis": render_eda_page,
        "Data Preprocessing": render_preprocessing_page,
        "Clustering & Evaluation": render_clustering_page,
        "Segment Visualization": render_visualization_page,
        "Targeted Marketing": render_marketing_page,
        "Customer Explorer": render_explorer_page,
        "Individual Prediction": render_prediction_page,
        "Reports & Export": render_report_page,
    }
    routes[selected_page]()


if __name__ == "__main__":
    if hasattr(st, "runtime") and not st.runtime.exists():
        import sys
        from pathlib import Path
        from streamlit.web import cli as stcli

        sys.argv = ["streamlit", "run", str(Path(__file__).resolve())]
        sys.exit(stcli.main())
    main()
