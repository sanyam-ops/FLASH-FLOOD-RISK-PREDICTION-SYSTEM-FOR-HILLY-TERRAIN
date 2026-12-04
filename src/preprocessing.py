"""Preprocessing building blocks: splitting, outlier clipping, pipelines."""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

import config
from src.feature_engineering import FloodFeatureEngineer


class QuantileClipper(BaseEstimator, TransformerMixin):
    """Outlier treatment by winsorising: clip each column to the [lower, upper]
    quantiles *learned from the training data only*."""

    def __init__(self, lower: float = 0.01, upper: float = 0.99):
        self.lower = lower
        self.upper = upper

    def fit(self, X, y=None):
        X = np.asarray(X, dtype=float)
        self.lo_ = np.nanquantile(X, self.lower, axis=0)
        self.hi_ = np.nanquantile(X, self.upper, axis=0)
        self.n_features_in_ = X.shape[1]
        return self

    def transform(self, X):
        X = np.asarray(X, dtype=float)
        return np.clip(X, self.lo_, self.hi_)

    def get_feature_names_out(self, input_features=None):
        return np.asarray(input_features, dtype=object) if input_features is not None else None


def split(df: pd.DataFrame):
    """Stratified train/test split (80/20). The test set is never used for
    fitting, tuning or model selection."""
    X = df[config.FEATURE_NAMES]
    y = df[config.TARGET]
    return train_test_split(
        X, y, test_size=config.TEST_SIZE, stratify=y, random_state=config.RANDOM_STATE
    )


def build_preprocessor(scale: bool) -> list:
    """Shared preprocessing steps.

    1. Feature engineering (stateless).
    2. Median imputation (learned from training folds).
    3. Outlier clipping at the 1st/99th percentile (learned from training folds).
    4. Standardisation (only for the linear model; trees do not need it).
    """
    steps = [
        ("engineer", FloodFeatureEngineer()),
        ("impute", SimpleImputer(strategy="median")),
        ("clip", QuantileClipper(0.01, 0.99)),
    ]
    if scale:
        steps.append(("scale", StandardScaler()))
    return steps


def transform_until_model(pipeline: Pipeline, X: pd.DataFrame) -> pd.DataFrame:
    """Run every step except the final estimator and return a named DataFrame."""
    from src.feature_engineering import engineered_feature_names

    Xt = pipeline[:-1].transform(X)
    return pd.DataFrame(np.asarray(Xt, dtype=float), columns=engineered_feature_names(), index=X.index)
