"""Data-driven targeted marketing strategy generator grounded in measured segment metrics."""

from __future__ import annotations

from typing import Any

import pandas as pd
import streamlit as st

from utils.helpers import render_section_header


def build_marketing_playbook(
    profiles_df: pd.DataFrame,
    df_seg: pd.DataFrame,
    mapping: dict[str, str | None],
) -> list[dict[str, Any]]:
    """Generate segment playbooks combining measured behavior with inferred campaign tactics."""
    inc_col = mapping.get("annual_income")
    spend_col = mapping.get("spending_score")
    freq_col = mapping.get("purchase_frequency")
    rec_col = mapping.get("recency")
    mon_col = mapping.get("monetary_value")

    base_inc = float(df_seg[inc_col].mean()) if inc_col and inc_col in df_seg else None
    base_spend = float(df_seg[spend_col].mean()) if spend_col and spend_col in df_seg else None
    base_freq = float(df_seg[freq_col].mean()) if freq_col and freq_col in df_seg else None
    base_rec = float(df_seg[rec_col].mean()) if rec_col and rec_col in df_seg else None

    playbooks: list[dict[str, Any]] = []

    for _, row in profiles_df.iterrows():
        seg = str(row["Segment"])
        count = int(row["Customers"])
        share = float(row["Share (%)"])

        measured_points: list[str] = [
            f"{count:,} customers representing {share:.1f}% of the active customer base."
        ]
        if "Avg Income" in row and base_inc:
            diff_pct = ((row["Avg Income"] - base_inc) / max(base_inc, 1)) * 100.0
            measured_points.append(
                f"Measured mean annual income is ${row['Avg Income']:,.0f} ({diff_pct:+.1f}% vs base average ${base_inc:,.0f})."
            )
        if "Avg Spending Score" in row and base_spend:
            diff_pts = row["Avg Spending Score"] - base_spend
            measured_points.append(
                f"Measured spending score averages {row['Avg Spending Score']:.1f}/100 ({diff_pts:+.1f} pts vs base mean {base_spend:.1f})."
            )
        if "Avg Purchase Frequency" in row and base_freq:
            measured_points.append(
                f"Observed purchase frequency is {row['Avg Purchase Frequency']:.1f} orders/yr (base mean {base_freq:.1f})."
            )
        if "Avg Recency (Days)" in row and base_rec:
            measured_points.append(
                f"Average recency since last order is {row['Avg Recency (Days)']:.0f} days (base mean {base_rec:.0f} days)."
            )
        if "Total Segment Revenue" in row:
            measured_points.append(
                f"Cumulative historical monetary contribution: ${row['Total Segment Revenue']:,.0f}."
            )

        # Infer targeted strategy based on measured profile characteristics
        if "Noise" in seg:
            objective = "Manual Account Audit & Anomaly Review"
            channels = "Account Management / Direct Outreach"
            tactics = [
                "Audit outlier purchasing patterns for bulk B2B buyers or data entry anomalies.",
                "Isolate high-monetary outliers for white-glove concierge outreach.",
                "Exclude statistical noise accounts from automated mass-discount rules.",
            ]
        elif "Premium" in seg:
            objective = "Retention, Advocacy & Margin Expansion"
            channels = "VIP Concierge · Private Previews · Dedicated Loyalty Portal"
            tactics = [
                "Launch invite-only VIP membership tier with complimentary priority shipping and dedicated support.",
                "Provide 72-hour early access to flagship product drops and limited-edition collections.",
                "Replace broad discounting with experiential perks, milestone gifts, and referral rewards.",
            ]
        elif "Potential Loyalist" in seg:
            objective = "Frequency Lift & Habit Formation"
            channels = "Personalized Email · In-App Recommendations · SMS Drops"
            tactics = [
                "Enroll customers in a points-per-order loyalty program to accelerate repeat cadence.",
                "Deploy personalized cross-sell recommendations anchored on top-performing categories.",
                "Run time-boxed 48-hour member exclusives rather than deep margin-eroding markdowns.",
            ]
        elif "High Income Low Spender" in seg:
            objective = "Wallet-Share Conversion & Value Discovery"
            channels = "Curated Lookbooks · Executive Briefings · Assisted Demos"
            tactics = [
                "Use personalized premium product demonstrations and curated editorial bundles showcasing quality.",
                "Offer low-friction white-glove onboarding, extended warranties, or private styling consultations.",
                "Test high-perceived-value incentives (complimentary upgrades or trial kits) over percentage coupons.",
            ]
        elif "At-Risk" in seg:
            objective = "Churn Prevention & Automated Win-Back"
            channels = "Triggered Win-Back Email · Retargeting Ads · Direct SMS Incentive"
            tactics = [
                "Trigger multi-step win-back email sequence calibrated to the segment's elevated recency window.",
                "Include a time-limited comeback credit or free-shipping voucher to remove friction on next order.",
                "Collect exit/friction feedback via a 1-click pulse survey to address service or assortment gaps.",
            ]
        elif "Budget" in seg:
            objective = "Basket Size Growth & Seasonal Capture"
            channels = "Promotional Digest · Bundle Merchandising · Seasonal Campaigns"
            tactics = [
                "Promote value-oriented multi-item bundles and threshold free-shipping tiers to raise AOV.",
                "Schedule targeted flash sales and seasonal clearance campaigns around payday cycles.",
                "Highlight price-match guarantees, subscription savings, and everyday essentials.",
            ]
        else:
            objective = "Steady Engagement & Gradual Tier Migration"
            channels = "Lifecycle Email · Dynamic Web Merchandising"
            tactics = [
                "Deliver lifecycle replenishment reminders timed to average order intervals.",
                "Test A/B upsell thresholds to nudge engaged core buyers toward the Potential Loyalist tier.",
                "Maintain consistent quarterly engagement without over-discounting.",
            ]

        playbooks.append(
            {
                "segment": seg,
                "customers": count,
                "share": share,
                "objective": objective,
                "channels": channels,
                "measured_behavior": measured_points,
                "recommended_tactics": tactics,
            }
        )

    return playbooks


def render_marketing_page() -> None:
    render_section_header(
        "Targeted Marketing Recommendations",
        "Actionable campaign playbooks separating measured segment behavior from inferred marketing opportunities.",
    )

    profiles: pd.DataFrame | None = st.session_state.get("segment_profiles")
    df_seg: pd.DataFrame | None = st.session_state.get("segmented_df")
    mapping = st.session_state.get("column_mapping", {})

    if profiles is None or df_seg is None:
        st.warning("No segmentation profiles available yet. Apply a clustering model first.")
        return

    playbooks = build_marketing_playbook(profiles, df_seg, mapping)

    for pb in playbooks:
        st.markdown('<div class="surface-panel">', unsafe_allow_html=True)
        h_left, h_right = st.columns([2.5, 1.0])
        with h_left:
            st.markdown(f"### {pb['segment']}")
            st.caption(f"Primary Objective: {pb['objective']}  |  Channels: {pb['channels']}")
        with h_right:
            st.metric("Segment Size", f"{pb['customers']:,}", f"{pb['share']:.1f}% of base")

        col_m, col_t = st.columns(2)
        with col_m:
            st.markdown("**Measured Purchasing Behavior**")
            for point in pb["measured_behavior"]:
                st.markdown(f"- {point}")
        with col_t:
            st.markdown("**Inferred Marketing Opportunities & Tactics**")
            for tactic in pb["recommended_tactics"]:
                st.markdown(f"- {tactic}")
        st.markdown("</div>", unsafe_allow_html=True)
