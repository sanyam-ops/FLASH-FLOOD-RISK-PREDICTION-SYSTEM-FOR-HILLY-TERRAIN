"""Loads the saved artefacts and serves validated predictions + explanations.

The prediction page, the API and the tests all go through this class, so the
live app uses exactly the preprocessing pipeline and model saved by
scripts/train_all.py.
"""
from __future__ import annotations

import json
import math
import threading

import joblib
import numpy as np
import pandas as pd

import config as C
from src.explainability import FloodExplainer, narrative


class ValidationError(ValueError):
    def __init__(self, errors: dict):
        super().__init__("; ".join(f"{k}: {v}" for k, v in errors.items()))
        self.errors = errors


def validate_input(payload) -> dict:
    """Strict validation: every feature required, numeric & in range, known categories."""
    if not isinstance(payload, dict):
        raise ValidationError({"_": "Request body must be a JSON object."})
    errors, clean = {}, {}
    for f in C.NUMERIC_FEATURES:
        v = payload.get(f)
        label = C.FEATURE_META[f]["label"]
        if v is None or (isinstance(v, str) and not v.strip()):
            errors[f] = f"{label} is required."
            continue
        if isinstance(v, bool):
            errors[f] = f"{label} must be a number."
            continue
        try:
            x = float(v)
        except (TypeError, ValueError):
            errors[f] = f"{label} must be a number."
            continue
        if not math.isfinite(x):
            errors[f] = f"{label} must be a finite number."
            continue
        lo, hi = C.FEATURE_RANGES[f]
        if not lo <= x <= hi:
            errors[f] = f"{label} must be between {lo:g} and {hi:g} {C.FEATURE_META[f]['unit']}.".strip()
            continue
        if f == "previous_flood_count" and x != int(x):
            errors[f] = f"{label} must be a whole number."
            continue
        clean[f] = x
    for f in C.CATEGORICAL_FEATURES:
        v = payload.get(f)
        if v is None or v == "":
            errors[f] = f"{C.FEATURE_META[f]['label']} is required."
        elif v not in C.CATEGORY_VALUES[f]:
            errors[f] = f"{C.FEATURE_META[f]['label']} must be one of: {', '.join(C.CATEGORY_VALUES[f])}."
        else:
            clean[f] = v
    if not errors and clean["cumulative_rainfall_mm"] + 1e-9 < clean["rainfall_intensity_mm_hr"] * 0.25:
        errors["cumulative_rainfall_mm"] = ("Cumulative rainfall is implausibly low for the given peak intensity "
                                            "(it should be at least ~15 minutes of rain at that rate).")
    if errors:
        raise ValidationError(errors)
    return clean


class Predictor:
    def __init__(self, models_dir=C.MODELS_DIR, reports_dir=C.REPORTS_DIR):
        self.classifier = joblib.load(models_dir / "risk_classifier.joblib")
        self.regressor = joblib.load(models_dir / "runoff_regressor.joblib")
        self.meta = json.loads((reports_dir / "model_metadata.json").read_text())
        exd = joblib.load(models_dir / "explainer_data.joblib")
        self.explainer = FloodExplainer(self.classifier, exd["background"], exd["lime_train"])
        self._lock = threading.Lock()

    @property
    def model_name(self):
        return self.meta["classifier"]["selected_model"]

    @staticmethod
    def to_frame(clean: dict) -> pd.DataFrame:
        return pd.DataFrame([{f: clean[f] for f in C.INPUT_FEATURES}])[C.INPUT_FEATURES]

    def predict(self, payload: dict, explain: bool = True) -> dict:
        clean = validate_input(payload)
        x = self.to_frame(clean)
        with self._lock:
            proba = self.classifier.predict_proba(x)[0]
            runoff = float(max(self.regressor.predict(x)[0], 0.0))
            k = int(np.argmax(proba))
            probs = {l: round(float(p), 4) for l, p in zip(C.RISK_LABELS, proba)}
            out = {
                "risk_level": C.RISK_LABELS[k],
                "risk_index": k,
                "probabilities": probs,
                "flood_probability": round(float(proba[2] + proba[3]), 4),
                "probability_is_calibrated": self.meta["classifier"]["calibration"]["deployed"].startswith(
                    "calibrated"),
                "runoff_mm": round(runoff, 2),
                "runoff_model": self.meta["regressor"]["selected_model"],
                "model_name": self.model_name,
                "inputs": clean,
            }
            if explain:
                sh = self.explainer.explain_shap(x, k)
                out["shap"] = sh
                out["explanation"] = narrative(sh, probs)
                out["top_factors"] = [c["feature"] for c in sh["contributions"] if c["shap"] > 0][:3]
        return out

    def lime(self, payload: dict) -> dict:
        clean = validate_input(payload)
        x = self.to_frame(clean)
        with self._lock:
            k = int(np.argmax(self.classifier.predict_proba(x)[0]))
            return self.explainer.explain_lime(x, k)
