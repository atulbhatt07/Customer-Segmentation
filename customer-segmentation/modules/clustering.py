"""Clustering models (K-Means, Hierarchical, DBSCAN), evaluation, and model comparison."""

from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from scipy.cluster.hierarchy import dendrogram, linkage
from sklearn.cluster import AgglomerativeClustering, DBSCAN, KMeans
from sklearn.metrics import calinski_harabasz_score, davies_bouldin_score, silhouette_score
from sklearn.neighbors import NearestCentroid

from utils.helpers import SEGMENT_PALETTE, apply_plotly_dark_theme, render_kpi_card, render_section_header


MODEL_PATH = Path(__file__).resolve().parent.parent / "models" / "trained_model.pkl"


def evaluate_clustering(X: np.ndarray, labels: np.ndarray) -> dict[str, float | int]:
    """Compute Silhouette, Davies-Bouldin, and Calinski-Harabasz excluding DBSCAN noise (-1)."""
    mask = labels != -1
    valid_X = X[mask]
    valid_labels = labels[mask]
    unique_clusters = np.unique(valid_labels)
    n_clusters = int(len(unique_clusters))
    n_noise = int((labels == -1).sum())

    if n_clusters < 2 or len(valid_X) <= n_clusters:
        return {
            "n_clusters": n_clusters,
            "noise_points": n_noise,
            "silhouette": np.nan,
            "davies_bouldin": np.nan,
            "calinski_harabasz": np.nan,
        }

    return {
        "n_clusters": n_clusters,
        "noise_points": n_noise,
        "silhouette": float(silhouette_score(valid_X, valid_labels)),
        "davies_bouldin": float(davies_bouldin_score(valid_X, valid_labels)),
        "calinski_harabasz": float(calinski_harabasz_score(valid_X, valid_labels)),
    }


def compute_elbow_and_silhouette(X: np.ndarray, k_min: int = 2, k_max: int = 9) -> dict[str, list[float | int]]:
    max_k = min(k_max, len(X) - 1)
    k_values = list(range(k_min, max(max_k + 1, k_min + 1)))
    inertias: list[float] = []
    silhouettes: list[float] = []

    for k in k_values:
        km = KMeans(n_clusters=k, n_init=10, random_state=42)
        labels = km.fit_predict(X)
        inertias.append(float(km.inertia_))
        silhouettes.append(float(silhouette_score(X, labels)))

    return {"k": k_values, "inertia": inertias, "silhouette": silhouettes}


def run_all_clustering_models(
    X: np.ndarray,
    k_kmeans: int,
    k_hier: int,
    linkage_method: str,
    dbscan_eps: float,
    dbscan_min_samples: int,
) -> dict[str, Any]:
    """Train K-Means, Hierarchical, and DBSCAN and return unified comparison metrics."""
    km = KMeans(n_clusters=k_kmeans, n_init=15, random_state=42)
    km_labels = km.fit_predict(X)
    km_metrics = evaluate_clustering(X, km_labels)

    hier = AgglomerativeClustering(n_clusters=k_hier, linkage=linkage_method)
    hier_labels = hier.fit_predict(X)
    hier_metrics = evaluate_clustering(X, hier_labels)

    dbscan = DBSCAN(eps=dbscan_eps, min_samples=dbscan_min_samples)
    db_labels = dbscan.fit_predict(X)
    db_metrics = evaluate_clustering(X, db_labels)

    rows = [
        {"Model": "K-Means", **km_metrics},
        {"Model": "Hierarchical", **hier_metrics},
        {"Model": "DBSCAN", **db_metrics},
    ]
    comparison_df = pd.DataFrame(rows)

    # Recommend model with highest Silhouette Score (tie-broken by lower Davies-Bouldin)
    valid_rows = comparison_df.dropna(subset=["silhouette"])
    if valid_rows.empty:
        recommended = "K-Means"
        reason = (
            "DBSCAN/Hierarchical did not yield >= 2 valid clusters under current parameters; "
            "K-Means is recommended as a reliable baseline."
        )
    else:
        best_idx = valid_rows["silhouette"].idxmax()
        recommended = str(valid_rows.loc[best_idx, "Model"])
        best_sil = float(valid_rows.loc[best_idx, "silhouette"])
        best_db = float(valid_rows.loc[best_idx, "davies_bouldin"])
        reason = (
            f"{recommended} achieved the highest Silhouette Score ({best_sil:.3f}) and a Davies-Bouldin Index of {best_db:.3f}. "
            "Note: final model selection should also weigh business interpretability and actionable segment sizes."
        )

    return {
        "comparison_df": comparison_df,
        "recommended_model": recommended,
        "recommendation_reason": reason,
        "models": {
            "K-Means": {"estimator": km, "labels": km_labels, "metrics": km_metrics},
            "Hierarchical": {"estimator": hier, "labels": hier_labels, "metrics": hier_metrics},
            "DBSCAN": {"estimator": dbscan, "labels": db_labels, "metrics": db_metrics},
        },
    }


def save_model_bundle(bundle: dict[str, Any], path: Path = MODEL_PATH) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(bundle, path)
    return path


def load_model_bundle(path: Path = MODEL_PATH) -> dict[str, Any] | None:
    if path.exists():
        return joblib.load(path)
    return None


def _ensure_predictable_classifier(X: np.ndarray, labels: np.ndarray, estimator: Any, model_name: str) -> Any:
    """Return an estimator supporting .predict(X); uses NearestCentroid for Hierarchical/DBSCAN."""
    if model_name == "K-Means" and hasattr(estimator, "predict"):
        return estimator
    mask = labels != -1
    clf = NearestCentroid()
    clf.fit(X[mask], labels[mask])
    return clf


def render_clustering_page() -> None:
    render_section_header(
        "Clustering & Model Evaluation",
        "Train and compare K-Means, Hierarchical Clustering, and DBSCAN using Silhouette, Davies-Bouldin, and Calinski-Harabasz metrics.",
    )

    X: np.ndarray | None = st.session_state.get("processed_features")
    df_clean: pd.DataFrame | None = st.session_state.get("cleaned_df")
    preprocessor = st.session_state.get("preprocessing_pipeline")
    cfg = st.session_state.get("preprocessing_config")

    if X is None or df_clean is None or preprocessor is None or cfg is None:
        st.warning("Run Data Preprocessing first so the scaled feature matrix is ready for clustering.")
        return

    elbow = compute_elbow_and_silhouette(X, k_min=2, k_max=9)
    best_auto_k = int(elbow["k"][int(np.argmax(elbow["silhouette"]))])

    with st.expander("K-Means Optimal Cluster Diagnostics (Elbow & Silhouette Curve)", expanded=True):
        c_elbow, c_sil = st.columns(2)
        with c_elbow:
            fig_elbow = go.Figure(
                go.Scatter(
                    x=elbow["k"],
                    y=elbow["inertia"],
                    mode="lines+markers",
                    line={"color": "#6366F1", "width": 2.5},
                    marker={"size": 7, "color": "#22D3EE"},
                )
            )
            apply_plotly_dark_theme(fig_elbow, height=310, title="Elbow Method (Inertia vs K)")
            fig_elbow.update_xaxes(title_text="Number of Clusters (K)", dtick=1)
            fig_elbow.update_yaxes(title_text="Within-Cluster SSE (Inertia)")
            st.plotly_chart(fig_elbow, width="stretch")

        with c_sil:
            fig_sil = go.Figure(
                go.Scatter(
                    x=elbow["k"],
                    y=elbow["silhouette"],
                    mode="lines+markers",
                    line={"color": "#10B981", "width": 2.5},
                    marker={"size": 7, "color": "#34D399"},
                )
            )
            apply_plotly_dark_theme(fig_sil, height=310, title="Silhouette Score vs K")
            fig_sil.update_xaxes(title_text="Number of Clusters (K)", dtick=1)
            fig_sil.update_yaxes(title_text="Mean Silhouette Score")
            st.plotly_chart(fig_sil, width="stretch")

        st.caption(f"Automatic silhouette optimum suggests K = {best_auto_k} clusters.")

    st.markdown("**Model Hyperparameters**")
    p1, p2, p3 = st.columns(3)
    with p1:
        use_auto_k = st.checkbox("Auto-select K-Means K (Silhouette)", value=True)
        k_kmeans = best_auto_k if use_auto_k else st.slider("K-Means clusters (K)", 2, 9, best_auto_k)
    with p2:
        k_hier = st.slider("Hierarchical clusters", 2, 9, best_auto_k)
        linkage_method = st.selectbox("Linkage method", ["ward", "complete", "average"])
    with p3:
        dbscan_eps = st.slider("DBSCAN epsilon (eps)", 0.3, 3.0, 0.9, step=0.05)
        dbscan_min = st.slider("DBSCAN min_samples", 3, 25, 8)

    if st.button("Train & Compare All Clustering Models", type="primary"):
        results = run_all_clustering_models(
            X=X,
            k_kmeans=k_kmeans,
            k_hier=k_hier,
            linkage_method=linkage_method,
            dbscan_eps=dbscan_eps,
            dbscan_min_samples=dbscan_min,
        )
        results["elbow"] = elbow
        results["k_kmeans"] = k_kmeans
        results["linkage_method"] = linkage_method
        results["active_model_name"] = results["recommended_model"]
        st.session_state["clustering_results"] = results
        st.success(f"Models trained. Recommended baseline: {results['recommended_model']}.")

    results = st.session_state.get("clustering_results")
    if results is None:
        return

    st.markdown("---")
    st.markdown("**Model Evaluation Comparison**")
    comp_df: pd.DataFrame = results["comparison_df"]
    display_comp = comp_df.copy()
    for col in ["silhouette", "davies_bouldin", "calinski_harabasz"]:
        display_comp[col] = display_comp[col].apply(lambda v: f"{v:.3f}" if pd.notna(v) else "N/A")
    display_comp.columns = [
        "Algorithm",
        "Clusters",
        "Noise Points",
        "Silhouette Score (Higher Better)",
        "Davies-Bouldin (Lower Better)",
        "Calinski-Harabasz (Higher Better)",
    ]
    st.dataframe(display_comp, width="stretch", hide_index=True)

    st.markdown(
        f'<div class="insight-item"><strong>Recommendation:</strong> {results["recommendation_reason"]}</div>',
        unsafe_allow_html=True,
    )

    active_choice = st.selectbox(
        "Select Active Model for Customer Segmentation & Persistence",
        options=["K-Means", "Hierarchical", "DBSCAN"],
        index=["K-Means", "Hierarchical", "DBSCAN"].index(results["active_model_name"]),
    )

    if st.button("Apply Selected Model & Save Pipeline", type="primary"):
        from modules.segmentation import assign_behavior_segment_names

        chosen = results["models"][active_choice]
        labels = chosen["labels"]

        mapping = st.session_state.get("column_mapping", {})
        segmented_df, cluster_to_seg, profiles_df = assign_behavior_segment_names(
            df_clean, labels, mapping
        )

        predictor = _ensure_predictable_classifier(X, labels, chosen["estimator"], active_choice)
        defaults = {}
        for col in cfg["numeric_cols"]:
            defaults[col] = float(df_clean[col].median())
        for col in cfg["categorical_cols"]:
            m = df_clean[col].mode(dropna=True)
            defaults[col] = str(m.iloc[0]) if not m.empty else "Unknown"

        bundle = {
            "algorithm": active_choice,
            "pipeline": preprocessor,
            "model": predictor,
            "numeric_cols": cfg["numeric_cols"],
            "categorical_cols": cfg["categorical_cols"],
            "cluster_to_segment": cluster_to_seg,
            "segment_profiles": profiles_df.to_dict(orient="records"),
            "column_mapping": mapping,
            "feature_defaults": defaults,
            "trained_at": datetime.now(timezone.utc).isoformat(),
        }
        saved_path = save_model_bundle(bundle)

        results["active_model_name"] = active_choice
        st.session_state["clustering_results"] = results
        st.session_state["segmented_df"] = segmented_df
        st.session_state["cluster_to_segment"] = cluster_to_seg
        st.session_state["segment_profiles"] = profiles_df
        st.session_state["model_bundle"] = bundle
        st.success(f"Applied '{active_choice}' segmentation and saved trained pipeline to {saved_path.name}.")

    with st.expander("Hierarchical Clustering Dendrogram", expanded=False):
        sample_limit = min(len(X), 120)
        Z = linkage(X[:sample_limit], method=results.get("linkage_method", "ward"))
        fig_dend, ax = plt.subplots(figsize=(10, 3.8), facecolor="#11141D")
        ax.set_facecolor("#11141D")
        dendrogram(Z, truncate_mode="lastp", p=24, leaf_rotation=45, leaf_font_size=8, ax=ax, color_threshold=0)
        ax.tick_params(colors="#94A3B8")
        ax.set_title(f"Hierarchical Dendrogram (First {sample_limit} Scaled Records)", color="#F8FAFC", fontsize=11)
        ax.set_ylabel("Linkage Distance", color="#94A3B8")
        for spine in ax.spines.values():
            spine.set_color("#1F2637")
        st.pyplot(fig_dend)
        plt.close(fig_dend)
