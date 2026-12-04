"""Feature engineering, outlier clipping, split and leakage safety."""
import numpy as np
import pandas as pd

import config
from src import data_loader
from src.feature_engineering import FloodFeatureEngineer, engineered_feature_names
from src.preprocessing import QuantileClipper, split


def test_feature_engineering_columns():
    X = pd.DataFrame([{f: 1.0 for f in config.FEATURE_NAMES}])
    X.loc[0, "basin_slope_pct"] = 40
    X.loc[0, "rain_max_hourly_p95_mm"] = 20
    X.loc[0, "area_km2"] = np.e - 1
    out = FloodFeatureEngineer().transform(X)
    assert list(out.columns) == engineered_feature_names()
    assert "area_km2" not in out.columns
    assert np.isclose(out.loc[0, "slope_x_rain"], 8.0)
    assert np.isclose(out.loc[0, "log_area"], 1.0)


def test_quantile_clipper_learns_from_fit_data_only():
    train = np.arange(100, dtype=float).reshape(-1, 1)
    clip = QuantileClipper(0.05, 0.95).fit(train)
    out = clip.transform(np.array([[-1000.0], [50.0], [1000.0]]))
    assert out[0, 0] == clip.lo_[0] and out[2, 0] == clip.hi_[0] and out[1, 0] == 50.0


def test_split_is_stratified_and_disjoint():
    df = data_loader.load_clean()
    X_tr, X_te, y_tr, y_te = split(df)
    assert len(X_tr) == 100 and len(X_te) == 25
    assert set(X_tr.index).isdisjoint(X_te.index)
    assert abs(y_tr.mean() - y_te.mean()) < 0.05


def test_saved_split_matches_code():
    df = data_loader.load_clean()
    _, X_te, _, _ = split(df)
    saved = pd.read_csv(config.TEST_FILE, dtype={config.ID_COL: str})
    assert sorted(saved[config.ID_COL]) == sorted(df.loc[X_te.index, config.ID_COL])
