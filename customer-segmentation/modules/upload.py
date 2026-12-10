"""Dataset upload, validation, column mapping, quick cleaning, and export."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import streamlit as st

from utils.helpers import render_kpi_card, render_section_header
from utils.validation import (
    CANONICAL_ROLES,
    auto_map_columns,
    validate_dataframe,
)


SAMPLE_PATH = Path(__file__).resolve().parent.parent / "data" / "sample_customers.csv"


def load_sample_dataset() -> pd.DataFrame:
    if not SAMPLE_PATH.exists():
        from data.generate_sample_data import generate_synthetic_customers

        generate_synthetic_customers(SAMPLE_PATH)
    return pd.read_csv(SAMPLE_PATH)


def reset_downstream_state(new_df: pd.DataFrame, name: str, is_sample: bool) -> None:
    st.session_state["raw_df"] = new_df.copy()
    st.session_state["cleaned_df"] = new_df.copy()
    st.session_state["dataset_name"] = name
    st.session_state["is_sample_dataset"] = is_sample
    st.session_state["column_mapping"] = auto_map_columns(new_df)
    for key in [
        "preprocessing_pipeline",
        "processed_features",
        "feature_names_out",
        "clustering_results",
        "segmented_df",
        "segment_profiles",
        "cluster_to_segment",
    ]:
        st.session_state.pop(key, None)


def render_upload_page() -> None:
    render_section_header(
        "Dataset Management",
        "Upload a customer CSV file, inspect data quality, map schema columns, and export cleaned records.",
    )

    col_upload, col_sample = st.columns([2.2, 1.0])

    with col_upload:
        uploaded_file = st.file_uploader(
            "Drag and drop a customer CSV dataset",
            type=["csv"],
            help="Supports customer demographic, behavioral, and RFM datasets (minimum 15 rows and 2 numeric columns).",
        )
        if uploaded_file is not None:
            file_token = f"{uploaded_file.name}_{uploaded_file.size}"
            if st.session_state.get("_last_uploaded_token") != file_token:
                try:
                    df_uploaded = pd.read_csv(uploaded_file)
                except Exception as exc:
                    st.error(f"Could not parse CSV file: {exc}")
                    return

                report = validate_dataframe(df_uploaded)
                if not report.is_valid:
                    for err in report.errors:
                        st.error(err)
                    return

                st.session_state["_last_uploaded_token"] = file_token
                reset_downstream_state(df_uploaded, uploaded_file.name, is_sample=False)
                st.success(
                    f"Loaded '{uploaded_file.name}' ({report.row_count:,} rows, {report.col_count} columns)."
                )

    with col_sample:
        st.markdown('<div class="surface-panel">', unsafe_allow_html=True)
        st.markdown("**Sample Synthetic Dataset**")
        st.caption(
            "600 synthetic customer records (fixed seed 42) spanning 5 realistic behavioral profiles."
        )
        if st.button("Load Sample Dataset", width="stretch", type="primary"):
            sample_df = load_sample_dataset()
            st.session_state.pop("_last_uploaded_token", None)
            reset_downstream_state(sample_df, "sample_customers.csv (Synthetic)", is_sample=True)
            st.success("Loaded synthetic sample dataset (600 records).")
            st.rerun()
        st.markdown("</div>", unsafe_allow_html=True)

    df: pd.DataFrame | None = st.session_state.get("cleaned_df")
    if df is None or df.empty:
        st.info("Upload a CSV dataset or load the synthetic sample dataset to begin.")
        return

    report = validate_dataframe(df)

    # Validation KPIs
    c1, c2, c3, c4 = st.columns(4)
    with c1:
        render_kpi_card("Records", f"{report.row_count:,}", st.session_state.get("dataset_name", ""))
    with c2:
        render_kpi_card("Features", f"{report.col_count}", f"{len(report.numeric_cols)} numeric · {len(report.categorical_cols)} categorical")
    with c3:
        render_kpi_card("Missing Cells", f"{report.missing_cells:,}", f"{report.missing_pct:.2f}% of total cells")
    with c4:
        render_kpi_card("Duplicate Rows", f"{report.duplicate_count:,}", "Exact row duplicates")

    if report.warnings:
        for warn in report.warnings:
            st.warning(warn)

    tab_preview, tab_schema, tab_mapping, tab_clean = st.tabs(
        ["Data Preview", "Types & Quality", "Column Mapping", "Quick Clean & Export"]
    )

    with tab_preview:
        rows_to_show = st.slider("Preview rows", min_value=10, max_value=min(200, len(df)), value=min(25, len(df)))
        st.dataframe(df.head(rows_to_show), width="stretch", height=380)

    with tab_schema:
        col_left, col_right = st.columns([1.6, 1.0])
        with col_left:
            st.markdown("**Detected Column Types & Missingness**")
            st.dataframe(report.dtype_summary, width="stretch", hide_index=True)
        with col_right:
            st.markdown("**Numeric Summary Statistics**")
            if report.numeric_cols:
                st.dataframe(df[report.numeric_cols].describe().T.round(2), width="stretch")
            else:
                st.info("No numeric columns detected.")

    with tab_mapping:
        st.caption(
            "Map your dataset's column names to analytical roles so KPIs, EDA, and segment profiling adapt automatically."
        )
        current_mapping = st.session_state.get("column_mapping", auto_map_columns(df))
        options = ["(None)"] + list(df.columns)
        updated_mapping: dict[str, str | None] = {}

        cols_grid = st.columns(2)
        for idx, (role, meta) in enumerate(CANONICAL_ROLES.items()):
            with cols_grid[idx % 2]:
                current_val = current_mapping.get(role)
                default_idx = options.index(current_val) if current_val in options else 0
                selected = st.selectbox(
                    meta["label"],
                    options=options,
                    index=default_idx,
                    key=f"map_{role}",
                )
                updated_mapping[role] = None if selected == "(None)" else selected

        if st.button("Save Column Mapping", type="primary"):
            st.session_state["column_mapping"] = updated_mapping
            st.success("Column mapping updated across all dashboard pages.")

    with tab_clean:
        st.caption("Apply immediate dataset cleaning actions or download the cleaned CSV.")
        clean_c1, clean_c2, clean_c3 = st.columns(3)
        with clean_c1:
            drop_dups = st.checkbox("Remove exact duplicate rows", value=True)
        with clean_c2:
            trim_strings = st.checkbox("Trim whitespace in text columns", value=True)
        with clean_c3:
            missing_action = st.selectbox(
                "Missing value quick-fix",
                ["Keep as-is (handle in Preprocessing)", "Drop rows with missing values", "Fill numeric median & categorical mode"],
            )

        if st.button("Apply Quick Cleaning"):
            cleaned = df.copy()
            if trim_strings:
                for col in cleaned.select_dtypes(include=["object", "string"]).columns:
                    cleaned[col] = cleaned[col].astype(str).str.strip().replace({"nan": pd.NA, "None": pd.NA})
            if drop_dups:
                cleaned = cleaned.drop_duplicates().reset_index(drop=True)
            if missing_action == "Drop rows with missing values":
                cleaned = cleaned.dropna().reset_index(drop=True)
            elif missing_action == "Fill numeric median & categorical mode":
                for col in cleaned.select_dtypes(include="number").columns:
                    cleaned[col] = cleaned[col].fillna(cleaned[col].median())
                for col in cleaned.select_dtypes(exclude="number").columns:
                    mode_vals = cleaned[col].mode(dropna=True)
                    fill_val = mode_vals.iloc[0] if not mode_vals.empty else "Unknown"
                    cleaned[col] = cleaned[col].fillna(fill_val)

            new_report = validate_dataframe(cleaned)
            if not new_report.is_valid:
                for err in new_report.errors:
                    st.error(err)
            else:
                st.session_state["cleaned_df"] = cleaned
                for key in [
                    "preprocessing_pipeline",
                    "processed_features",
                    "feature_names_out",
                    "clustering_results",
                    "segmented_df",
                ]:
                    st.session_state.pop(key, None)
                st.success(f"Cleaned dataset ready: {len(cleaned):,} rows retained.")
                st.rerun()

        csv_bytes = df.to_csv(index=False).encode("utf-8")
        st.download_button(
            label="Download Cleaned Dataset (CSV)",
            data=csv_bytes,
            file_name="cleaned_customers.csv",
            mime="text/csv",
        )
