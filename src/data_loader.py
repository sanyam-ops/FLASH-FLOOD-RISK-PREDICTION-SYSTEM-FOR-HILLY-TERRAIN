"""Data loading, schema validation and cleaning (domain checks + duplicates)."""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from config import (CATEGORICAL_FEATURES, CATEGORY_VALUES, CLASS_TARGET, FEATURE_RANGES, INPUT_FEATURES,
                    NUMERIC_FEATURES, RAW_DATA_FILE, REGRESSION_TARGET, RISK_LABELS)

REQUIRED_COLUMNS = INPUT_FEATURES + [CLASS_TARGET, REGRESSION_TARGET]


class SchemaError(ValueError):
    pass


def load_raw(path=RAW_DATA_FILE) -> pd.DataFrame:
    """Load a raw CSV and check that it follows the project schema.

    Any real dataset with the same column names can be dropped in here.
    """
    df = pd.read_csv(path)
    validate_schema(df)
    return df


def validate_schema(df: pd.DataFrame) -> None:
    missing = [c for c in REQUIRED_COLUMNS if c not in df.columns]
    if missing:
        raise SchemaError(f"Missing required columns: {missing}")
    for c in NUMERIC_FEATURES + [REGRESSION_TARGET]:
        if not pd.api.types.is_numeric_dtype(df[c]):
            raise SchemaError(f"Column {c} must be numeric")
    bad_labels = set(df[CLASS_TARGET].dropna().unique()) - set(RISK_LABELS)
    if bad_labels:
        raise SchemaError(f"Unknown risk labels: {bad_labels}")


@dataclass
class CleaningReport:
    rows_in: int = 0
    duplicates_removed: int = 0
    invalid_values: dict = field(default_factory=dict)
    invalid_categories: dict = field(default_factory=dict)
    rows_dropped_missing_target: int = 0
    missing_before: dict = field(default_factory=dict)
    missing_after_cleaning: dict = field(default_factory=dict)
    rows_out: int = 0

    def to_dict(self):
        return self.__dict__.copy()


def clean(df: pd.DataFrame) -> tuple[pd.DataFrame, CleaningReport]:
    """Deterministic, row-wise cleaning that does not learn from the data.

    * exact duplicates (ignoring nothing) are dropped
    * physically impossible values -> NaN (imputed later inside the pipeline,
      so imputation statistics are learnt on the training split only)
    * unknown categories -> NaN
    * rows without targets are dropped
    """
    rep = CleaningReport(rows_in=len(df))
    rep.missing_before = {c: int(df[c].isna().sum()) for c in INPUT_FEATURES}
    out = df.drop_duplicates().copy()
    rep.duplicates_removed = len(df) - len(out)
    for c, (lo, hi) in FEATURE_RANGES.items():
        bad = (out[c] < lo) | (out[c] > hi)
        rep.invalid_values[c] = int(bad.sum())
        out.loc[bad, c] = np.nan
    for c in CATEGORICAL_FEATURES:
        bad = out[c].notna() & ~out[c].isin(CATEGORY_VALUES[c])
        rep.invalid_categories[c] = int(bad.sum())
        out.loc[bad, c] = np.nan
    before = len(out)
    out = out.dropna(subset=[CLASS_TARGET, REGRESSION_TARGET])
    rep.rows_dropped_missing_target = before - len(out)
    rep.missing_after_cleaning = {c: int(out[c].isna().sum()) for c in INPUT_FEATURES}
    rep.rows_out = len(out)
    return out.reset_index(drop=True), rep
