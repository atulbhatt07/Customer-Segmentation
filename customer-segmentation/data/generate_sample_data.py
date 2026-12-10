"""Synthetic customer dataset generator for testing and demonstration.

Generates 600 realistic, reproducible synthetic customer records with
behavioral, demographic, and RFM-style purchasing attributes.
"""

from __future__ import annotations

import csv
import math
import os
import random
from pathlib import Path


def _clamp(value: float, low: float, high: float) -> float:
    return max(low, min(high, value))


def generate_synthetic_customers(
    output_path: Path, num_records: int = 600, seed: int = 42
) -> Path:
    rng = random.Random(seed)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    genders = ["Female", "Male", "Non-Binary"]
    gender_weights = [0.51, 0.46, 0.03]
    categories = [
        "Electronics",
        "Apparel",
        "Home & Living",
        "Beauty & Wellness",
        "Groceries",
    ]

    # Five realistic behavioral customer archetypes
    archetypes = [
        {
            "weight": 0.20,  # Premium Customers
            "age_mu": 41,
            "age_sd": 8.5,
            "inc_mu": 114000,
            "inc_sd": 16500,
            "spend_mu": 84,
            "spend_sd": 8.0,
            "freq_mu": 30,
            "freq_sd": 6.5,
            "rec_mu": 16,
            "rec_sd": 10.0,
            "cat_weights": [0.34, 0.28, 0.20, 0.12, 0.06],
        },
        {
            "weight": 0.23,  # Potential Loyalists
            "age_mu": 31,
            "age_sd": 6.5,
            "inc_mu": 65000,
            "inc_sd": 10500,
            "spend_mu": 77,
            "spend_sd": 8.5,
            "freq_mu": 21,
            "freq_sd": 4.5,
            "rec_mu": 24,
            "rec_sd": 13.0,
            "cat_weights": [0.22, 0.34, 0.14, 0.22, 0.08],
        },
        {
            "weight": 0.22,  # Budget Customers
            "age_mu": 35,
            "age_sd": 11.0,
            "inc_mu": 32500,
            "inc_sd": 7200,
            "spend_mu": 52,
            "spend_sd": 9.5,
            "freq_mu": 13,
            "freq_sd": 3.8,
            "rec_mu": 46,
            "rec_sd": 19.0,
            "cat_weights": [0.10, 0.24, 0.16, 0.15, 0.35],
        },
        {
            "weight": 0.17,  # High Income Low Spenders
            "age_mu": 47,
            "age_sd": 9.5,
            "inc_mu": 108000,
            "inc_sd": 15000,
            "spend_mu": 21,
            "spend_sd": 7.5,
            "freq_mu": 6,
            "freq_sd": 2.4,
            "rec_mu": 88,
            "rec_sd": 28.0,
            "cat_weights": [0.30, 0.14, 0.32, 0.10, 0.14],
        },
        {
            "weight": 0.18,  # At-Risk Customers
            "age_mu": 44,
            "age_sd": 12.0,
            "inc_mu": 49500,
            "inc_sd": 14000,
            "spend_mu": 18,
            "spend_sd": 7.0,
            "freq_mu": 4,
            "freq_sd": 1.8,
            "rec_mu": 235,
            "rec_sd": 58.0,
            "cat_weights": [0.16, 0.22, 0.20, 0.16, 0.26],
        },
    ]

    weights = [a["weight"] for a in archetypes]
    rows: list[dict[str, object]] = []

    for idx in range(num_records):
        arch = rng.choices(archetypes, weights=weights, k=1)[0]
        customer_id = f"CUST-{1001 + idx}"
        gender = rng.choices(genders, weights=gender_weights, k=1)[0]
        age = int(round(_clamp(rng.gauss(arch["age_mu"], arch["age_sd"]), 19, 72)))
        annual_income = int(
            round(_clamp(rng.gauss(arch["inc_mu"], arch["inc_sd"]), 16500, 152000) / 100.0)
            * 100
        )
        spending_score = int(
            round(_clamp(rng.gauss(arch["spend_mu"], arch["spend_sd"]), 3, 99))
        )
        purchase_frequency = int(
            round(_clamp(rng.gauss(arch["freq_mu"], arch["freq_sd"]), 1, 48))
        )
        recency = int(
            round(_clamp(rng.gauss(arch["rec_mu"], arch["rec_sd"]), 1, 360))
        )
        tenure_factor = _clamp(rng.gauss(2.4, 0.9), 0.6, 5.5)
        total_purchases = max(
            purchase_frequency,
            int(round(purchase_frequency * tenure_factor + rng.randint(0, 6))),
        )

        # Monetary Value reflects order volume, income tier, and spending propensity
        avg_ticket = (
            28.0
            + (annual_income / 1000.0) * 1.15
            + spending_score * 0.95
            + rng.gauss(0, 12.0)
        )
        avg_ticket = _clamp(avg_ticket, 18.0, 420.0)
        monetary_value = round(total_purchases * avg_ticket, 2)
        category = rng.choices(categories, weights=arch["cat_weights"], k=1)[0]

        rows.append(
            {
                "CustomerID": customer_id,
                "Gender": gender,
                "Age": age,
                "Annual Income": annual_income,
                "Spending Score": spending_score,
                "Purchase Frequency": purchase_frequency,
                "Total Purchases": total_purchases,
                "Recency": recency,
                "Monetary Value": monetary_value,
                "Preferred Category": category,
            }
        )

    fieldnames = list(rows[0].keys())
    with output_path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)

    return output_path


if __name__ == "__main__":
    default_out = Path(__file__).resolve().parent / "sample_customers.csv"
    out = generate_synthetic_customers(default_out)
    print(f"Generated synthetic dataset at {out}")
