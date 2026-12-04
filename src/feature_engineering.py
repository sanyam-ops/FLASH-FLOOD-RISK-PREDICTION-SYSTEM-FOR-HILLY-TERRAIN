"""Feature engineering steps that run *inside* the sklearn pipeline."""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin

import config


class FloodFeatureEngineer(BaseEstimator, TransformerMixin):
    """Add domain features to the 16 raw inputs.

    * log_area      = log(1 + area_km2). Watershed areas are strongly right-skewed
                      (2 km² to 265 km²); the log makes the relation closer to linear.
    * slope_x_rain  = basin_slope_pct * rain_max_hourly_p95_mm / 100. Steep slopes
                      matter most when intense rain falls on them, so the product
                      captures the interaction that triggers fast runoff.

    The raw area column is replaced by its log; everything else is kept.
    The transformer is stateless, so it cannot leak information between splits.
    """

    def fit(self, X, y=None):
        return self

    def transform(self, X):
        X = pd.DataFrame(X, columns=config.FEATURE_NAMES).copy()
        X["log_area"] = np.log1p(X["area_km2"].clip(lower=0))
        X["slope_x_rain"] = X["basin_slope_pct"] * X["rain_max_hourly_p95_mm"] / 100.0
        X = X.drop(columns=["area_km2"])
        return X

    def get_feature_names_out(self, input_features=None):
        names = [f for f in config.FEATURE_NAMES if f != "area_km2"]
        return np.array(names + ["log_area", "slope_x_rain"], dtype=object)


def engineered_feature_names() -> list[str]:
    return list(FloodFeatureEngineer().get_feature_names_out())


def pretty_name(feature: str) -> str:
    """Human-readable name for any model feature (raw or engineered)."""
    labels = {f[0]: f[1] for f in config.FEATURES}
    labels.update({"log_area": "Watershed area (log)", "slope_x_rain": "Slope × extreme rainfall"})
    return labels.get(feature, feature)
