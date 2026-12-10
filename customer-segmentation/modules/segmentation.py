"""Behavioral customer segment naming and dynamic segment profiling."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from utils.validation import get_mapped_col


def _z_score(value: float | None, series: pd.Series | None) -> float:
    if value is None or series is None or series.dropna().empty:
        return 0.0
    std = float(series.std())
    if std <= 1e-9:
        return 0.0
    return (value - float(series.mean())) / std


def assign_behavior_segment_names(
    df: pd.DataFrame,
    labels: np.ndarray,
    mapping: dict[str, str | None],
) -> tuple[pd.DataFrame, dict[int, str], pd.DataFrame]:
    """Assign meaningful business segment names based on measured cluster behavior."""
    out = df.copy()
    out["Cluster"] = labels

    inc_col = get_mapped_col(mapping, "annual_income", out)
    spend_col = get_mapped_col(mapping, "spending_score", out)
    freq_col = get_mapped_col(mapping, "purchase_frequency", out)
    rec_col = get_mapped_col(mapping, "recency", out)
    mon_col = get_mapped_col(mapping, "monetary_value", out)
    age_col = get_mapped_col(mapping, "age", out)

    unique_clusters = sorted(int(c) for c in np.unique(labels))
    cluster_to_segment: dict[int, str] = {}
    used_names: dict[str, int] = {}

    # Compute raw scores per cluster to rank & label semantically without collisions
    cluster_stats: list[dict[str, Any]] = []
    for cid in unique_clusters:
        if cid == -1:
            cluster_to_segment[-1] = "Noise / Outliers"
            continue

        sub = out[out["Cluster"] == cid]
        inc_val = float(sub[inc_col].mean()) if inc_col else None
        spend_val = float(sub[spend_col].mean()) if spend_col else None
        freq_val = float(sub[freq_col].mean()) if freq_col else None
        rec_val = float(sub[rec_col].mean()) if rec_col else None
        mon_val = float(sub[mon_col].mean()) if mon_col else None
        age_val = float(sub[age_col].mean()) if age_col else None

        z_inc = _z_score(inc_val, out[inc_col] if inc_col else None)
        z_spend = _z_score(spend_val, out[spend_col] if spend_col else None)
        z_freq = _z_score(freq_val, out[freq_col] if freq_col else None)
        z_rec = _z_score(rec_val, out[rec_col] if rec_col else None)
        z_mon = _z_score(mon_val, out[mon_col] if mon_col else None)

        # Fallback if spending_score absent: use monetary_value or purchase_frequency
        propensity = z_spend if spend_col else (z_mon if mon_col else z_freq)
        value_score = (z_inc + propensity + z_freq - 0.5 * z_rec)

        cluster_stats.append(
            {
                "cid": cid,
                "z_inc": z_inc,
                "z_spend": propensity,
                "z_freq": z_freq,
                "z_rec": z_rec,
                "value_score": value_score,
                "age_val": age_val,
            }
        )

    # Sort highest value first so primary segments claim canonical names cleanly
    cluster_stats.sort(key=lambda item: item["value_score"], reverse=True)

    for item in cluster_stats:
        cid = item["cid"]
        z_inc = item["z_inc"]
        z_spend = item["z_spend"]
        z_freq = item["z_freq"]
        z_rec = item["z_rec"]

        if rec_col and z_rec > 0.75 and z_spend < -0.25:
            base_name = "At-Risk Customers"
        elif z_inc >= 0.45 and z_spend >= 0.35:
            base_name = "Premium Customers"
        elif z_inc >= 0.45 and z_spend < -0.25:
            base_name = "High Income Low Spenders"
        elif z_spend >= 0.35 and z_inc < 0.45:
            base_name = "Potential Loyalists"
        elif z_inc < -0.35 and z_spend >= -0.35:
            base_name = "Budget Customers"
        elif z_spend < -0.45 and z_freq < -0.35:
            base_name = "At-Risk Customers"
        else:
            base_name = "Core Regulars"

        if base_name in used_names:
            used_names[base_name] += 1
            suffix = " (High Engagement)" if z_freq > 0.2 else f" (Tier {used_names[base_name]})"
            final_name = f"{base_name}{suffix}"
        else:
            used_names[base_name] = 1
            final_name = base_name

        cluster_to_segment[cid] = final_name

    out["Segment"] = out["Cluster"].map(cluster_to_segment)

    # Build rich profile summary dataframe
    total_n = max(len(out), 1)
    profile_rows: list[dict[str, Any]] = []
    for cid in unique_clusters:
        seg_name = cluster_to_segment[cid]
        sub = out[out["Cluster"] == cid]
        row: dict[str, Any] = {
            "Cluster": cid,
            "Segment": seg_name,
            "Customers": int(len(sub)),
            "Share (%)": round(len(sub) / total_n * 100.0, 1),
        }
        if age_col:
            row["Avg Age"] = round(float(sub[age_col].mean()), 1)
        if inc_col:
            row["Avg Income"] = round(float(sub[inc_col].mean()), 0)
        if spend_col:
            row["Avg Spending Score"] = round(float(sub[spend_col].mean()), 1)
        if freq_col:
            row["Avg Purchase Frequency"] = round(float(sub[freq_col].mean()), 1)
        if rec_col:
            row["Avg Recency (Days)"] = round(float(sub[rec_col].mean()), 1)
        if mon_col:
            row["Avg Monetary Value"] = round(float(sub[mon_col].mean()), 2)
            row["Total Segment Revenue"] = round(float(sub[mon_col].sum()), 2)

        profile_rows.append(row)

    profiles_df = pd.DataFrame(profile_rows).sort_values("Customers", ascending=False).reset_index(drop=True)
    return out, cluster_to_segment, profiles_df
