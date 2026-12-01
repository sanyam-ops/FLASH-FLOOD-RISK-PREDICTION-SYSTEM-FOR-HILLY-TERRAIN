"""Domain-driven feature engineering, implemented as a sklearn transformer so
that exactly the same transformation runs at training and prediction time."""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin

ENGINEERED_FEATURES = {
    "rain_slope_index": "rainfall intensity x sin(slope): proxy for fast overland flow energy",
    "antecedent_wetness": "cumulative rainfall x soil moisture / 100: how saturated the ground becomes",
    "river_proximity": "exp(-distance / 1000 m): decays from 1 at the channel to ~0 far away",
    "storm_duration_h": "cumulative rainfall / intensity: approximate storm duration in hours",
    "log_cumulative_rain": "log(1 + cumulative rainfall): compresses the heavy right tail",
}


class FeatureEngineer(BaseEstimator, TransformerMixin):
    """Adds engineered columns to a DataFrame of (imputed) raw inputs."""

    def fit(self, X, y=None):
        self.feature_names_in_ = np.asarray(list(X.columns), dtype=object)
        return self

    def transform(self, X):
        X = X.copy()
        X["rain_slope_index"] = X["rainfall_intensity_mm_hr"] * np.sin(np.radians(X["slope_deg"]))
        X["antecedent_wetness"] = X["cumulative_rainfall_mm"] * X["soil_moisture_pct"] / 100.0
        X["river_proximity"] = np.exp(-X["distance_from_river_m"] / 1000.0)
        X["storm_duration_h"] = X["cumulative_rainfall_mm"] / np.maximum(X["rainfall_intensity_mm_hr"], 0.5)
        X["log_cumulative_rain"] = np.log1p(X["cumulative_rainfall_mm"])
        return X

    def get_feature_names_out(self, input_features=None):
        base = list(self.feature_names_in_) if input_features is None else list(input_features)
        return np.asarray(base + list(ENGINEERED_FEATURES), dtype=object)
