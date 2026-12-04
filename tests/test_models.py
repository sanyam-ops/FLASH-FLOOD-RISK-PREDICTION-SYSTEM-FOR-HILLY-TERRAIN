"""Model loading and the prediction pipeline."""
import joblib
import numpy as np
import pandas as pd
import pytest

import config
from src.evaluation import risk_level
from src.predictor import InputValidationError, get_predictor, validate_input


@pytest.mark.parametrize("name", list(config.MODEL_FILES))
def test_model_loads_and_predicts_probabilities(name):
    pipe = joblib.load(config.MODEL_FILES[name])
    test = pd.read_csv(config.TEST_FILE)
    p = pipe.predict_proba(test[config.FEATURE_NAMES])[:, 1]
    assert p.shape == (25,) and np.all((p >= 0) & (p <= 1))


def test_saved_metrics_match_reloaded_model(metadata):
    """The test-set AUC in metrics.json is reproduced by the saved model file."""
    import json
    from sklearn.metrics import roc_auc_score
    metrics = json.loads(config.METRICS_FILE.read_text())
    test = pd.read_csv(config.TEST_FILE)
    for name, path in config.MODEL_FILES.items():
        p = joblib.load(path).predict_proba(test[config.FEATURE_NAMES])[:, 1]
        assert abs(roc_auc_score(test[config.TARGET], p) - metrics["models"][name]["test"]["metrics"]["roc_auc"]) < 1e-9


def test_metrics_are_sane():
    import json
    m = json.loads(config.METRICS_FILE.read_text())
    assert m["selected_model"] in config.MODEL_FILES
    for r in m["models"].values():
        assert 0.5 < r["cv"]["roc_auc"]["mean"] <= 1
        assert 0.5 < r["nested_cv"]["roc_auc"]["mean"] <= 1
        assert sum(map(sum, r["test"]["confusion_matrix"])) == 25


def test_predictor_end_to_end(example):
    res = get_predictor().predict(example)
    assert res["risk_level"] in {"Low", "Moderate", "High", "Very High"}
    assert set(res["results"]) == set(config.MODEL_FILES)
    for name, r in res["results"].items():
        assert 0 <= r["probability"] <= 1
        assert r["risk_level"] == risk_level(r["probability"])
        assert r["explanation"]["contributions"]
        assert isinstance(r["explanation"]["summary"], str) and r["explanation"]["summary"]


def test_shap_values_add_up_for_random_forest(example):
    """base value + sum(SHAP) == model probability (SHAP additivity)."""
    pred = get_predictor()
    X = pd.DataFrame([example])[config.FEATURE_NAMES]
    exp = pred.explainers["random_forest"].explain_one(X)
    total = exp["base_value"] + sum(c["shap"] for c in exp["contributions"])
    assert abs(total - pred.pipelines["random_forest"].predict_proba(X)[0, 1]) < 1e-6


def test_shap_values_add_up_for_logistic_regression(example):
    pred = get_predictor()
    X = pd.DataFrame([example])[config.FEATURE_NAMES]
    exp = pred.explainers["logistic_regression"].explain_one(X)
    logit = exp["base_value"] + sum(c["shap"] for c in exp["contributions"])
    p = pred.pipelines["logistic_regression"].predict_proba(X)[0, 1]
    assert abs(1 / (1 + np.exp(-logit)) - p) < 1e-6


def test_higher_slope_raises_risk(example):
    """Monotonic sanity check using the two strongest real drivers."""
    low = dict(example, channel_slope_pct=1.0, melton_index=30.0, relief_m=150.0)
    hi = dict(example, channel_slope_pct=22.0, melton_index=500.0, relief_m=1500.0)
    pred = get_predictor()
    assert pred.predict(hi)["probability"] > pred.predict(low)["probability"]


@pytest.mark.parametrize("p,level", [(0.0, "Low"), (0.249, "Low"), (0.25, "Moderate"), (0.6, "High"), (0.75, "Very High"), (1.0, "Very High")])
def test_risk_bands(p, level):
    assert risk_level(p) == level


class TestValidation:
    def test_accepts_numeric_strings(self, example):
        clean = validate_input({k: str(v) for k, v in example.items()})
        assert clean["basin_slope_pct"] == example["basin_slope_pct"]

    def test_missing_field(self, example):
        bad = dict(example); bad.pop("relief_m")
        with pytest.raises(InputValidationError) as e:
            validate_input(bad)
        assert "relief_m" in e.value.errors

    @pytest.mark.parametrize("value", ["abc", "", None, True, float("nan"), float("inf")])
    def test_bad_values(self, example, value):
        with pytest.raises(InputValidationError):
            validate_input(dict(example, ksat_mm_h=value))

    def test_out_of_range(self, example):
        with pytest.raises(InputValidationError) as e:
            validate_input(dict(example, basin_slope_pct=-1))
        assert "basin_slope_pct" in e.value.errors

    def test_sand_plus_clay(self, example):
        with pytest.raises(InputValidationError) as e:
            validate_input(dict(example, sand_pct=70, clay_pct=40))
        assert "clay_pct" in e.value.errors

    def test_not_a_dict(self):
        with pytest.raises(InputValidationError):
            validate_input([1, 2, 3])
