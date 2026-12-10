"""Data preprocessing pipeline with leakage-safe ColumnTransformer persistence."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
import streamlit as st
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import MinMaxScaler, OneHotEncoder, StandardScaler

from utils.helpers import render_kpi_card, render_section_header
from utils.validation import detect_column_types


def detect_iqr_outliers(df: pd.DataFrame, numeric_cols: list[str], factor: float = 1.5) -> pd.DataFrame:
    rows = []
    for col in numeric_cols:
        series = df[col].dropna()
        if series.empty:
            continue
        q1 = float(series.quantile(0.25))
        q3 = float(series.quantile(0.75))
        iqr = q3 - q1
        lower = q1 - factor * iqr
        upper = q3 + factor * iqr
        count = int(((series < lower) | (series > upper)).sum())
        rows.append(
            {
                "Feature": col,
                "Q1": round(q1, 2),
                "Q3": round(q3, 2),
                "Lower Fence": round(lower, 2),
                "Upper Fence": round(upper, 2),
                "Outliers": count,
                "Outlier (%)": round((count / max(len(series), 1)) * 100.0, 2),
            }
        )
    return pd.DataFrame(rows)


def treat_outliers(
    df: pd.DataFrame,
    numeric_cols: list[str],
    strategy: str,
    factor: float = 1.5,
) -> tuple[pd.DataFrame, int]:
    """Apply outlier capping (Winsorization) or removal without mutating input df."""
    if strategy == "None":
        return df.copy(), 0

    out = df.copy()
    mask_keep = pd.Series(True, index=out.index)
    affected = 0

    for col in numeric_cols:
        series = out[col].dropna()
        if series.empty:
            continue
        q1 = float(series.quantile(0.25))
        q3 = float(series.quantile(0.75))
        iqr = q3 - q1
        lower = q1 - factor * iqr
        upper = q3 + factor * iqr

        if strategy == "Cap via IQR (Winsorize)":
            col_outliers = ((out[col] < lower) | (out[col] > upper)).sum()
            affected += int(col_outliers)
            out[col] = out[col].clip(lower=lower, upper=upper)
        elif strategy == "Remove Outlier Rows (IQR)":
            valid = out[col].isna() | ((out[col] >= lower) & (out[col] <= upper))
            mask_keep &= valid

    if strategy == "Remove Outlier Rows (IQR)":
        affected = int((~mask_keep).sum())
        out = out.loc[mask_keep].reset_index(drop=True)

    return out, affected


def build_and_fit_pipeline(
    df: pd.DataFrame,
    numeric_cols: list[str],
    categorical_cols: list[str],
    numeric_impute: str = "median",
    scaler_name: str = "StandardScaler",
) -> tuple[ColumnTransformer, np.ndarray, list[str]]:
    """Build and fit a scikit-learn ColumnTransformer for clustering and prediction."""
    scaler = StandardScaler() if scaler_name == "StandardScaler" else MinMaxScaler()

    transformers: list[tuple[str, Any, list[str]]] = []
    if numeric_cols:
        num_pipe = Pipeline(
            steps=[
                ("imputer", SimpleImputer(strategy=numeric_impute)),
                ("scaler", scaler),
            ]
        )
        transformers.append(("num", num_pipe, numeric_cols))

    if categorical_cols:
        cat_pipe = Pipeline(
            steps=[
                ("imputer", SimpleImputer(strategy="most_frequent")),
                ("encoder", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
            ]
        )
        transformers.append(("cat", cat_pipe, categorical_cols))

    preprocessor = ColumnTransformer(transformers=transformers, remainder="drop")
    transformed = preprocessor.fit_transform(df[numeric_cols + categorical_cols])

    feature_names: list[str] = []
    for name, trans, cols in preprocessor.transformers_:
        if name == "num":
            feature_names.extend(cols)
        elif name == "cat":
            encoder: OneHotEncoder = trans.named_steps["encoder"]
            feature_names.extend(list(encoder.get_feature_names_out(cols)))

    return preprocessor, np.asarray(transformed, dtype=float), feature_names


def render_preprocessing_page() -> None:
    render_section_header(
        "Data Preprocessing",
        "Configure missing value imputation, duplicate removal, outlier treatment, categorical encoding, and feature scaling.",
    )

    df_source: pd.DataFrame | None = st.session_state.get("cleaned_df")
    if df_source is None or df_source.empty:
        st.warning("No dataset loaded. Please upload or load the sample dataset first.")
        return

    numeric_cols, categorical_cols, _ = detect_column_types(df_source)

    with st.expander("Outlier Inspection (IQR 1.5x Fence Analysis)", expanded=False):
        outlier_df = detect_iqr_outliers(df_source, numeric_cols)
        if outlier_df.empty:
            st.info("No numeric features available for outlier detection.")
        else:
            st.dataframe(outlier_df, width="stretch", hide_index=True)

    col_left, col_right = st.columns(2)

    with col_left:
        st.markdown("**1. Feature Selection**")
        default_num = [
            c
            for c in numeric_cols
            if c.lower() not in {"customerid", "id"}
        ]
        selected_numeric = st.multiselect(
            "Numeric features for clustering",
            options=numeric_cols,
            default=default_num[: min(6, len(default_num))],
            help="Select at least 2 numeric features that capture purchasing behavior or demographics.",
        )
        selected_categorical = st.multiselect(
            "Categorical features to one-hot encode (optional)",
            options=categorical_cols,
            default=[],
            help="Encoding high-cardinality text columns adds dimensions; keep categorical encoding focused.",
        )

    with col_right:
        st.markdown("**2. Cleaning & Scaling Pipeline**")
        remove_dups = st.checkbox("Remove duplicate records before fitting", value=True)
        numeric_impute = st.selectbox(
            "Missing value strategy (Numeric)",
            options=["median", "mean"],
            index=0,
        )
        outlier_strategy = st.selectbox(
            "Outlier treatment (IQR 1.5x)",
            options=["None", "Cap via IQR (Winsorize)", "Remove Outlier Rows (IQR)"],
            index=1,
        )
        scaler_choice = st.selectbox(
            "Feature scaling method",
            options=["StandardScaler", "MinMaxScaler"],
            index=0,
            help="StandardScaler centers features to unit variance; MinMaxScaler bounds features to [0, 1].",
        )

    if len(selected_numeric) < 2 and (len(selected_numeric) + len(selected_categorical)) < 2:
        st.error("Select at least 2 numeric features (or 2+ total features) to build the preprocessing pipeline.")
        return

    if st.button("Build & Fit Preprocessing Pipeline", type="primary"):
        working = df_source.copy()
        removed_dups = 0
        if remove_dups:
            before = len(working)
            working = working.drop_duplicates().reset_index(drop=True)
            removed_dups = before - len(working)

        working, outlier_affected = treat_outliers(working, selected_numeric, outlier_strategy)

        if len(working) < 15:
            st.error("Too few rows remain after outlier removal. Choose Winsorization or keep rows.")
            return

        preprocessor, matrix, feature_names = build_and_fit_pipeline(
            working,
            numeric_cols=selected_numeric,
            categorical_cols=selected_categorical,
            numeric_impute=numeric_impute,
            scaler_name=scaler_choice,
        )

        st.session_state["cleaned_df"] = working
        st.session_state["preprocessing_pipeline"] = preprocessor
        st.session_state["processed_features"] = matrix
        st.session_state["feature_names_out"] = feature_names
        st.session_state["preprocessing_config"] = {
            "numeric_cols": selected_numeric,
            "categorical_cols": selected_categorical,
            "numeric_impute": numeric_impute,
            "outlier_strategy": outlier_strategy,
            "scaler": scaler_choice,
            "removed_dups": removed_dups,
            "outlier_affected": outlier_affected,
        }
        # Invalidate stale clustering when feature matrix changes
        for key in ["clustering_results", "segmented_df", "segment_profiles", "cluster_to_segment"]:
            st.session_state.pop(key, None)

        st.success(
            f"Fitted {scaler_choice} pipeline on {matrix.shape[0]:,} records across {matrix.shape[1]} transformed features."
        )

    matrix: np.ndarray | None = st.session_state.get("processed_features")
    feature_names_out: list[str] | None = st.session_state.get("feature_names_out")
    cfg = st.session_state.get("preprocessing_config")

    if matrix is not None and feature_names_out is not None and cfg is not None:
        st.markdown("---")
        k1, k2, k3, k4 = st.columns(4)
        with k1:
            render_kpi_card("Prepared Records", f"{matrix.shape[0]:,}", f"Duplicates removed: {cfg['removed_dups']}")
        with k2:
            render_kpi_card("Model Input Features", f"{matrix.shape[1]}", f"Scaler: {cfg['scaler']}")
        with k3:
            render_kpi_card("Outliers Treated", f"{cfg['outlier_affected']:,}", cfg["outlier_strategy"])
        with k4:
            render_kpi_card("Imputation", cfg["numeric_impute"].title(), "Applied inside sklearn Pipeline")

        st.markdown("**Transformed Feature Matrix Preview (Leakage-Free)**")
        preview_df = pd.DataFrame(matrix[:15], columns=feature_names_out).round(3)
        st.dataframe(preview_df, width="stretch")
