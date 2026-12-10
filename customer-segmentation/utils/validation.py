"""Dataset validation, column type detection, and flexible schema mapping."""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd


CANONICAL_ROLES: dict[str, dict[str, Any]] = {
    "customer_id": {
        "label": "Customer ID",
        "required": False,
        "numeric": False,
        "patterns": [r"customer[_\s-]*id", r"cust[_\s-]*id", r"^id$", r"user[_\s-]*id", r"client[_\s-]*id"],
    },
    "gender": {
        "label": "Gender",
        "required": False,
        "numeric": False,
        "patterns": [r"gender", r"genre", r"sex"],
    },
    "age": {
        "label": "Age",
        "required": False,
        "numeric": True,
        "patterns": [r"^age$", r"customer[_\s-]*age", r"years"],
    },
    "annual_income": {
        "label": "Annual Income",
        "required": False,
        "numeric": True,
        "patterns": [r"annual[_\s-]*income", r"income", r"salary", r"earnings"],
    },
    "spending_score": {
        "label": "Spending Score",
        "required": False,
        "numeric": True,
        "patterns": [r"spending[_\s-]*score", r"spend[_\s-]*score", r"score"],
    },
    "purchase_frequency": {
        "label": "Purchase Frequency",
        "required": False,
        "numeric": True,
        "patterns": [r"purchase[_\s-]*freq", r"frequency", r"orders[_\s-]*per", r"visits"],
    },
    "total_purchases": {
        "label": "Total Purchases",
        "required": False,
        "numeric": True,
        "patterns": [r"total[_\s-]*purchases", r"total[_\s-]*orders", r"num[_\s-]*purchases", r"purchases"],
    },
    "recency": {
        "label": "Recency (Days)",
        "required": False,
        "numeric": True,
        "patterns": [r"recency", r"days[_\s-]*since", r"last[_\s-]*purchase"],
    },
    "monetary_value": {
        "label": "Monetary Value",
        "required": False,
        "numeric": True,
        "patterns": [r"monetary", r"total[_\s-]*spend", r"ltv", r"clv", r"revenue", r"amount"],
    },
    "preferred_category": {
        "label": "Preferred Category",
        "required": False,
        "numeric": False,
        "patterns": [r"category", r"segment[_\s-]*pref", r"product[_\s-]*line", r"department"],
    },
}


@dataclass
class ValidationReport:
    is_valid: bool
    errors: list[str]
    warnings: list[str]
    row_count: int
    col_count: int
    duplicate_count: int
    missing_cells: int
    missing_pct: float
    numeric_cols: list[str]
    categorical_cols: list[str]
    id_like_cols: list[str]
    dtype_summary: pd.DataFrame


def detect_column_types(df: pd.DataFrame) -> tuple[list[str], list[str], list[str]]:
    """Classify columns into numeric, categorical, and identifier-like columns."""
    numeric_cols: list[str] = []
    categorical_cols: list[str] = []
    id_like_cols: list[str] = []

    n_rows = max(len(df), 1)
    for col in df.columns:
        col_lower = str(col).strip().lower()
        series = df[col]
        is_id_name = bool(re.search(r"(^id$|_id$|customerid|cust_id|userid)", col_lower))
        if pd.api.types.is_numeric_dtype(series):
            unique_ratio = series.nunique(dropna=True) / n_rows
            if is_id_name and unique_ratio > 0.85:
                id_like_cols.append(col)
            else:
                numeric_cols.append(col)
        else:
            unique_ratio = series.nunique(dropna=True) / n_rows
            if is_id_name or (unique_ratio > 0.90 and n_rows > 30):
                id_like_cols.append(col)
            else:
                categorical_cols.append(col)

    return numeric_cols, categorical_cols, id_like_cols


def validate_dataframe(df: pd.DataFrame | None) -> ValidationReport:
    """Run comprehensive structural and quality checks on an uploaded dataframe."""
    if df is None or df.empty:
        return ValidationReport(
            is_valid=False,
            errors=["Dataset is empty or could not be parsed."],
            warnings=[],
            row_count=0,
            col_count=0,
            duplicate_count=0,
            missing_cells=0,
            missing_pct=0.0,
            numeric_cols=[],
            categorical_cols=[],
            id_like_cols=[],
            dtype_summary=pd.DataFrame(),
        )

    errors: list[str] = []
    warnings: list[str] = []

    if df.columns.duplicated().any():
        errors.append("Dataset contains duplicate column names. Rename duplicate headers before continuing.")

    numeric_cols, categorical_cols, id_like_cols = detect_column_types(df)
    row_count, col_count = df.shape

    if row_count < 15:
        errors.append(
            f"Dataset has only {row_count} rows. At least 15 customer records are required for reliable clustering."
        )
    if len(numeric_cols) < 2:
        errors.append(
            f"Found {len(numeric_cols)} numeric feature(s). At least 2 numeric behavioral/demographic features are required."
        )

    duplicate_count = int(df.duplicated().sum())
    missing_cells = int(df.isna().sum().sum())
    total_cells = max(row_count * col_count, 1)
    missing_pct = round((missing_cells / total_cells) * 100.0, 2)

    if duplicate_count > 0:
        warnings.append(f"Detected {duplicate_count} duplicate row(s). Consider removing duplicates in Preprocessing.")
    if missing_cells > 0:
        warnings.append(f"Detected {missing_cells} missing cell(s) ({missing_pct}% of dataset). Impute or drop before clustering.")

    dtype_rows = []
    for col in df.columns:
        s = df[col]
        role_type = (
            "Identifier"
            if col in id_like_cols
            else ("Numeric" if col in numeric_cols else "Categorical")
        )
        miss = int(s.isna().sum())
        dtype_rows.append(
            {
                "Column": str(col),
                "Detected Type": role_type,
                "Pandas Dtype": str(s.dtype),
                "Non-Null": int(s.notna().sum()),
                "Missing": miss,
                "Missing (%)": round((miss / max(row_count, 1)) * 100.0, 2),
                "Unique Values": int(s.nunique(dropna=True)),
            }
        )

    dtype_summary = pd.DataFrame(dtype_rows)

    return ValidationReport(
        is_valid=len(errors) == 0,
        errors=errors,
        warnings=warnings,
        row_count=row_count,
        col_count=col_count,
        duplicate_count=duplicate_count,
        missing_cells=missing_cells,
        missing_pct=missing_pct,
        numeric_cols=numeric_cols,
        categorical_cols=categorical_cols,
        id_like_cols=id_like_cols,
        dtype_summary=dtype_summary,
    )


def auto_map_columns(df: pd.DataFrame) -> dict[str, str | None]:
    """Heuristically map dataset columns to canonical customer analytics roles."""
    mapping: dict[str, str | None] = {role: None for role in CANONICAL_ROLES}
    used_cols: set[str] = set()
    numeric_cols, _, _ = detect_column_types(df)

    for role, meta in CANONICAL_ROLES.items():
        patterns: list[str] = meta["patterns"]
        requires_numeric: bool = meta["numeric"]
        for col in df.columns:
            if col in used_cols:
                continue
            if requires_numeric and col not in numeric_cols:
                continue
            normalized = str(col).strip().lower()
            if any(re.search(pat, normalized) for pat in patterns):
                mapping[role] = col
                used_cols.add(col)
                break

    return mapping


def get_mapped_col(mapping: dict[str, str | None], role: str, df: pd.DataFrame) -> str | None:
    """Return mapped column name only if present in dataframe."""
    col = mapping.get(role)
    if col and col in df.columns:
        return col
    return None
