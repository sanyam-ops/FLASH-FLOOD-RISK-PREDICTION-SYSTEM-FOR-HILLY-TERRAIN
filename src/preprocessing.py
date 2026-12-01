"""Leak-free preprocessing pipeline.

All statistics (imputation medians/modes, IQR outlier bounds, encoder
categories, scaler means/variances) are learnt inside a sklearn Pipeline, so
they are fitted on the training split only and reused unchanged on
validation, test and live predictions.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import MinMaxScaler, OneHotEncoder, StandardScaler

from config import (CATEGORICAL_FEATURES, CATEGORY_VALUES, INPUT_FEATURES, NUMERIC_FEATURES, RANDOM_STATE,
                    TEST_SIZE, VAL_SIZE)
from src.feature_engineering import ENGINEERED_FEATURES, FeatureEngineer


class IQRCapper(BaseEstimator, TransformerMixin):
    """Winsorises numeric columns to [Q1 - k*IQR, Q3 + k*IQR] learnt on fit data."""

    def __init__(self, columns=None, k: float = 1.5):
        self.columns = columns
        self.k = k

    def fit(self, X, y=None):
        cols = self.columns or list(X.select_dtypes("number").columns)
        q1 = X[cols].quantile(0.25)
        q3 = X[cols].quantile(0.75)
        iqr = q3 - q1
        self.lower_ = (q1 - self.k * iqr).to_dict()
        self.upper_ = (q3 + self.k * iqr).to_dict()
        self.columns_ = cols
        self.feature_names_in_ = np.asarray(list(X.columns), dtype=object)
        return self

    def transform(self, X):
        X = X.copy()
        for c in self.columns_:
            X[c] = X[c].clip(self.lower_[c], self.upper_[c])
        return X

    def n_capped(self, X):
        return {c: int(((X[c] < self.lower_[c]) | (X[c] > self.upper_[c])).sum()) for c in self.columns_}

    def get_feature_names_out(self, input_features=None):
        return self.feature_names_in_


# Heavy-tailed variables where capping is applied. Rainfall extremes are
# *signal* for flood risk, so they are deliberately NOT capped.
CAP_COLUMNS = ["drainage_density_km_km2", "distance_from_river_m", "temperature_c", "soil_moisture_pct"]


def make_imputer() -> ColumnTransformer:
    ct = ColumnTransformer(
        [("num", SimpleImputer(strategy="median"), NUMERIC_FEATURES),
         ("cat", SimpleImputer(strategy="most_frequent"), CATEGORICAL_FEATURES)],
        verbose_feature_names_out=False,
    )
    return ct.set_output(transform="pandas")


def make_encoder_scaler(scaler: str = "standard") -> ColumnTransformer:
    num_cols = NUMERIC_FEATURES + list(ENGINEERED_FEATURES)
    scaler_obj = {"standard": StandardScaler(), "minmax": MinMaxScaler(), "none": "passthrough"}[scaler]
    ct = ColumnTransformer(
        [("num", scaler_obj, num_cols),
         ("cat", OneHotEncoder(categories=[CATEGORY_VALUES[c] for c in CATEGORICAL_FEATURES],
                               handle_unknown="ignore", sparse_output=False), CATEGORICAL_FEATURES)],
        verbose_feature_names_out=False,
    )
    return ct.set_output(transform="pandas")


def build_preprocessor(scaler: str = "standard") -> Pipeline:
    return Pipeline([
        ("impute", make_imputer()),
        ("cap_outliers", IQRCapper(columns=CAP_COLUMNS, k=1.5)),
        ("engineer", FeatureEngineer()),
        ("encode_scale", make_encoder_scaler(scaler)),
    ])


def coerce_types(X: pd.DataFrame) -> pd.DataFrame:
    X = X[INPUT_FEATURES].copy()
    for c in NUMERIC_FEATURES:
        X[c] = pd.to_numeric(X[c], errors="coerce").astype("float64")
    for c in CATEGORICAL_FEATURES:
        X[c] = X[c].astype(object).where(X[c].notna(), np.nan)
    return X


def split_data(df: pd.DataFrame, target: str, stratify: bool = True):
    """60 / 20 / 20 stratified train / validation / test split."""
    X = coerce_types(df)
    y = df[target]
    strat = y if stratify else None
    X_tmp, X_test, y_tmp, y_test = train_test_split(X, y, test_size=TEST_SIZE, random_state=RANDOM_STATE,
                                                    stratify=strat)
    val_frac = VAL_SIZE / (1 - TEST_SIZE)
    strat2 = y_tmp if stratify else None
    X_train, X_val, y_train, y_val = train_test_split(X_tmp, y_tmp, test_size=val_frac,
                                                      random_state=RANDOM_STATE, stratify=strat2)
    return X_train, X_val, X_test, y_train, y_val, y_test
