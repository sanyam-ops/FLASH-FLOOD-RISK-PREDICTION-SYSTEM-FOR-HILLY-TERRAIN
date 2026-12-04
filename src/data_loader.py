"""Load, validate and clean the raw watershed dataset."""
from __future__ import annotations

import numpy as np
import pandas as pd

import config


class DataValidationError(ValueError):
    """Raised when the raw file does not match the expected schema."""


def load_raw(path=config.RAW_DATA_FILE) -> pd.DataFrame:
    """Read the original Excel file exactly as published on Zenodo."""
    return pd.read_excel(path)


def validate_raw(df: pd.DataFrame) -> dict:
    """Check the schema and basic sanity of the raw data. Returns a report dict."""
    missing_cols = [c for c in config.COLUMN_MAP if c not in df.columns]
    if missing_cols:
        raise DataValidationError(f"Missing expected columns: {missing_cols}")
    labels = set(df[config.TARGET_RAW].dropna().unique())
    if not labels <= {0, 1}:
        raise DataValidationError(f"Unexpected label values: {labels}")
    numeric = df.drop(columns=["ID"]).apply(pd.to_numeric, errors="coerce")
    non_numeric = int(numeric.isna().sum().sum() - df.drop(columns=["ID"]).isna().sum().sum())
    if non_numeric:
        raise DataValidationError(f"{non_numeric} non-numeric values found in numeric columns")
    return {
        "rows": int(len(df)),
        "columns": int(df.shape[1]),
        "missing_values": int(df.isna().sum().sum()),
        "duplicate_rows": int(df.duplicated().sum()),
        "duplicate_ids": int(df["ID"].duplicated().sum()),
        "negative_values": int((numeric.drop(columns=[config.TARGET_RAW]) < 0).sum().sum()),
        "label_counts": {str(k): int(v) for k, v in df[config.TARGET_RAW].value_counts().sort_index().items()},
    }


def clean(df: pd.DataFrame) -> pd.DataFrame:
    """Rename to English, drop duplicates and rows without a label, fix dtypes.

    Missing feature values are *not* filled here: imputation is learned inside
    the model pipeline from the training split only, to avoid data leakage.
    """
    out = df.rename(columns=config.COLUMN_MAP)[list(config.COLUMN_MAP.values())].copy()
    out[config.ID_COL] = out[config.ID_COL].astype(str)
    out = out.drop_duplicates()
    out = out.drop_duplicates(subset=[config.ID_COL])
    out = out.dropna(subset=[config.TARGET])
    out[config.TARGET] = out[config.TARGET].astype(int)
    num_cols = [c for c in out.columns if c not in (config.ID_COL, config.TARGET)]
    out[num_cols] = out[num_cols].apply(pd.to_numeric, errors="coerce").astype(float)
    # Negative values are physically impossible for every variable in this table.
    out[num_cols] = out[num_cols].mask(out[num_cols] < 0, np.nan)
    return out.reset_index(drop=True)


def load_clean() -> pd.DataFrame:
    """Load the processed CSV written by the training script (or rebuild it)."""
    if config.CLEAN_DATA_FILE.exists():
        df = pd.read_csv(config.CLEAN_DATA_FILE, dtype={config.ID_COL: str})
        return df
    return clean(load_raw())


def iqr_outlier_counts(df: pd.DataFrame, columns) -> dict:
    """Number of values outside [Q1 - 1.5*IQR, Q3 + 1.5*IQR] for each column."""
    counts = {}
    for c in columns:
        q1, q3 = df[c].quantile([0.25, 0.75])
        iqr = q3 - q1
        lo, hi = q1 - 1.5 * iqr, q3 + 1.5 * iqr
        counts[c] = int(((df[c] < lo) | (df[c] > hi)).sum())
    return counts
