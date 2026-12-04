"""Data loading, validation and cleaning."""
import numpy as np
import pandas as pd
import pytest

import config
from src import data_loader


@pytest.fixture(scope="module")
def raw():
    return data_loader.load_raw()


def test_raw_file_shape_and_labels(raw):
    assert raw.shape == (125, 56)
    assert set(raw[config.TARGET_RAW].unique()) == {0, 1}


def test_validate_report(raw):
    rep = data_loader.validate_raw(raw)
    assert rep["rows"] == 125
    assert rep["missing_values"] == 0
    assert rep["duplicate_rows"] == 0
    assert rep["label_counts"] == {"0": 57, "1": 68}


def test_validate_rejects_missing_column(raw):
    with pytest.raises(data_loader.DataValidationError):
        data_loader.validate_raw(raw.drop(columns=["Pendiente cuenca [%]"]))


def test_validate_rejects_bad_labels(raw):
    bad = raw.copy()
    bad.loc[0, config.TARGET_RAW] = 3
    with pytest.raises(data_loader.DataValidationError):
        data_loader.validate_raw(bad)


def test_clean_renames_and_dedups(raw):
    doubled = pd.concat([raw, raw.iloc[:3]], ignore_index=True)
    df = data_loader.clean(doubled)
    assert len(df) == 125
    assert set(config.FEATURE_NAMES) <= set(df.columns)
    assert df[config.TARGET].dtype.kind == "i"


def test_clean_turns_negative_into_nan(raw):
    bad = raw.copy()
    bad.loc[0, "Área [km²]"] = -5
    df = data_loader.clean(bad)
    assert np.isnan(df.loc[0, "area_km2"])


def test_iqr_outliers_counts(raw):
    df = data_loader.clean(raw)
    counts = data_loader.iqr_outlier_counts(df, ["area_km2"])
    assert counts["area_km2"] >= 0
