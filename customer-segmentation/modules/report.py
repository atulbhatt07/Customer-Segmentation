"""Comprehensive executive reporting with CSV, PDF, and trained model exports."""

from __future__ import annotations

import io
from datetime import datetime, timezone

import joblib
import pandas as pd
import streamlit as st
from fpdf import FPDF

from modules.marketing import build_marketing_playbook
from utils.helpers import render_section_header
from utils.validation import validate_dataframe


def _pdf_safe(text: str) -> str:
    """Sanitize Unicode characters for standard PDF core fonts."""
    replacements = {
        "\u2014": "-",
        "\u2013": "-",
        "\u2018": "'",
        "\u2019": "'",
        "\u201c": '"',
        "\u201d": '"',
        "\u2022": "*",
        "\u00b7": "|",
    }
    for src, dst in replacements.items():
        text = text.replace(src, dst)
    return text.encode("latin-1", errors="replace").decode("latin-1")


def generate_pdf_report(
    dataset_name: str,
    df_seg: pd.DataFrame,
    profiles_df: pd.DataFrame,
    clustering_results: dict | None,
    playbooks: list[dict],
) -> bytes:
    """Create a multi-section executive PDF report using fpdf2."""
    val_report = validate_dataframe(df_seg)

    pdf = FPDF()
    pdf.set_auto_page_break(auto=True, margin=15)
    pdf.add_page()

    # Title Banner
    pdf.set_font("Helvetica", "B", 18)
    pdf.cell(0, 10, _pdf_safe("Customer Segmentation & Targeted Marketing Report"), ln=True)
    pdf.set_font("Helvetica", "", 10)
    generated_ts = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
    pdf.cell(0, 6, _pdf_safe(f"Dataset: {dataset_name}  |  Generated: {generated_ts}"), ln=True)
    pdf.ln(4)

    # 1. Dataset & Quality Summary
    pdf.set_font("Helvetica", "B", 13)
    pdf.cell(0, 8, "1. Dataset Overview & Data Quality", ln=True)
    pdf.set_font("Helvetica", "", 10)
    pdf.multi_cell(
        0,
        5.5,
        _pdf_safe(
            f"Records analyzed: {val_report.row_count:,} | Features: {val_report.col_count} | "
            f"Missing cells: {val_report.missing_cells:,} ({val_report.missing_pct:.2f}%) | "
            f"Duplicate rows remaining: {val_report.duplicate_count:,}."
        ),
    )
    pdf.ln(3)

    # 2. Methodology & Model Comparison
    pdf.set_font("Helvetica", "B", 13)
    pdf.cell(0, 8, "2. Clustering Methodology & Evaluation", ln=True)
    pdf.set_font("Helvetica", "", 10)
    if clustering_results:
        active = clustering_results.get("active_model_name", "K-Means")
        pdf.multi_cell(
            0,
            5.5,
            _pdf_safe(
                f"Active Model: {active}. {clustering_results.get('recommendation_reason', '')}"
            ),
        )
        pdf.ln(2)
        comp_df: pd.DataFrame = clustering_results["comparison_df"]
        for _, mrow in comp_df.iterrows():
            sil = f"{mrow['silhouette']:.3f}" if pd.notna(mrow["silhouette"]) else "N/A"
            db = f"{mrow['davies_bouldin']:.3f}" if pd.notna(mrow["davies_bouldin"]) else "N/A"
            ch = f"{mrow['calinski_harabasz']:.1f}" if pd.notna(mrow["calinski_harabasz"]) else "N/A"
            pdf.cell(
                0,
                5.5,
                _pdf_safe(
                    f"  - {mrow['Model']}: Clusters={int(mrow['n_clusters'])}, Noise={int(mrow['noise_points'])}, "
                    f"Silhouette={sil}, Davies-Bouldin={db}, Calinski-Harabasz={ch}"
                ),
                ln=True,
            )
    pdf.ln(3)

    # 3. Customer Segment Profiles
    pdf.set_font("Helvetica", "B", 13)
    pdf.cell(0, 8, "3. Customer Segment Profiles", ln=True)
    pdf.set_font("Helvetica", "", 9.5)
    for _, prow in profiles_df.iterrows():
        parts = [f"{prow['Segment']}: {int(prow['Customers']):,} customers ({prow['Share (%)']}%)"]
        if "Avg Income" in prow:
            parts.append(f"Avg Income ${prow['Avg Income']:,.0f}")
        if "Avg Spending Score" in prow:
            parts.append(f"Spend {prow['Avg Spending Score']:.1f}/100")
        if "Avg Purchase Frequency" in prow:
            parts.append(f"Freq {prow['Avg Purchase Frequency']:.1f}/yr")
        if "Avg Recency (Days)" in prow:
            parts.append(f"Recency {prow['Avg Recency (Days)']:.0f}d")
        pdf.multi_cell(0, 5.2, _pdf_safe("  * " + " | ".join(parts)))
    pdf.ln(3)

    # 4. Targeted Marketing Playbooks
    pdf.set_font("Helvetica", "B", 13)
    pdf.cell(0, 8, "4. Targeted Marketing Recommendations", ln=True)
    for pb in playbooks:
        pdf.set_font("Helvetica", "B", 10.5)
        pdf.cell(0, 6.5, _pdf_safe(f"{pb['segment']} - {pb['objective']}"), ln=True)
        pdf.set_font("Helvetica", "", 9.5)
        for m in pb["measured_behavior"][:3]:
            pdf.multi_cell(0, 5, _pdf_safe(f"    [Measured] {m}"))
        for t in pb["recommended_tactics"]:
            pdf.multi_cell(0, 5, _pdf_safe(f"    [Action] {t}"))
        pdf.ln(1.5)

    output = pdf.output(dest="S")
    if isinstance(output, str):
        return output.encode("latin-1")
    return bytes(output)


def render_report_page() -> None:
    render_section_header(
        "Executive Reports & Export",
        "Review consolidated methodology, segment profiles, and download CSV, PDF, and serialized model artifacts.",
    )

    df_seg: pd.DataFrame | None = st.session_state.get("segmented_df")
    profiles: pd.DataFrame | None = st.session_state.get("segment_profiles")
    clustering_results = st.session_state.get("clustering_results")
    bundle = st.session_state.get("model_bundle")
    mapping = st.session_state.get("column_mapping", {})
    dataset_name = st.session_state.get("dataset_name", "Customer Dataset")

    if df_seg is None or profiles is None:
        st.warning("No segmentation results available to generate a report. Apply a clustering model first.")
        return

    playbooks = build_marketing_playbook(profiles, df_seg, mapping)
    val_report = validate_dataframe(df_seg)

    # Report Summary Preview
    st.markdown('<div class="surface-panel">', unsafe_allow_html=True)
    st.markdown("### Report Summary Preview")
    st.markdown(
        f"**Dataset:** {dataset_name} ({val_report.row_count:,} records, {val_report.col_count} columns)  \n"
        f"**Missing Cells:** {val_report.missing_cells:,} ({val_report.missing_pct:.2f}%)  \n"
        f"**Active Clustering Algorithm:** {clustering_results.get('active_model_name', 'N/A') if clustering_results else 'N/A'}"
    )
    st.dataframe(profiles, width="stretch", hide_index=True)
    st.markdown("</div>", unsafe_allow_html=True)

    # Export Downloads
    d1, d2, d3 = st.columns(3)

    with d1:
        csv_bytes = df_seg.to_csv(index=False).encode("utf-8")
        st.download_button(
            label="Download Segmented CSV",
            data=csv_bytes,
            file_name="customer_segments_labeled.csv",
            mime="text/csv",
            width="stretch",
            type="primary",
        )

    with d2:
        pdf_bytes = generate_pdf_report(
            dataset_name=dataset_name,
            df_seg=df_seg,
            profiles_df=profiles,
            clustering_results=clustering_results,
            playbooks=playbooks,
        )
        st.download_button(
            label="Download Segmentation Report (PDF)",
            data=pdf_bytes,
            file_name="customer_segmentation_report.pdf",
            mime="application/pdf",
            width="stretch",
        )

    with d3:
        if bundle is not None:
            buf = io.BytesIO()
            joblib.dump(bundle, buf)
            st.download_button(
                label="Download Trained Model (.pkl)",
                data=buf.getvalue(),
                file_name="trained_model.pkl",
                mime="application/octet-stream",
                width="stretch",
            )
        else:
            st.info("Apply a clustering model to enable .pkl download.")
