"""Inference service used by the web app and the API.

It loads the two saved pipelines (preprocessing + model in one object), so the
prediction page always applies exactly the same feature schema, imputation,
outlier clipping, scaling and model that were used during training.
"""
from __future__ import annotations

import json
from functools import lru_cache

import joblib
import numpy as np
import pandas as pd

import config
from src.evaluation import risk_level
from src.explainability import ModelExplainer


class InputValidationError(ValueError):
    def __init__(self, errors: dict):
        super().__init__("Invalid input")
        self.errors = errors


def validate_input(payload: dict) -> dict:
    """Validate a raw JSON/form payload. Returns clean floats or raises."""
    if not isinstance(payload, dict):
        raise InputValidationError({"_": "Request body must be a JSON object."})
    errors, clean = {}, {}
    for name in config.FEATURE_NAMES:
        raw = payload.get(name)
        if raw is None or (isinstance(raw, str) and raw.strip() == ""):
            errors[name] = "This field is required."
            continue
        if isinstance(raw, bool):
            errors[name] = "Must be a number."
            continue
        try:
            val = float(raw)
        except (TypeError, ValueError):
            errors[name] = "Must be a number."
            continue
        if not np.isfinite(val):
            errors[name] = "Must be a finite number."
            continue
        lo, hi = config.INPUT_LIMITS[name]
        if not lo <= val <= hi:
            errors[name] = f"Must be between {lo} and {hi}."
            continue
        clean[name] = val
    if not errors and clean["sand_pct"] + clean["clay_pct"] > 100:
        errors["clay_pct"] = "Sand + clay cannot exceed 100%."
    if errors:
        raise InputValidationError(errors)
    return clean


class FloodRiskPredictor:
    def __init__(self):
        self.metadata = json.loads(config.METADATA_FILE.read_text())
        self.pipelines = {name: joblib.load(path) for name, path in config.MODEL_FILES.items()}
        background = pd.read_csv(config.TRAIN_FILE)[config.FEATURE_NAMES]
        self.explainers = {name: ModelExplainer(name, pipe, background)
                           for name, pipe in self.pipelines.items()}
        self.primary = self.metadata["selected_model"]

    def predict(self, payload: dict) -> dict:
        values = validate_input(payload)
        X = pd.DataFrame([values], columns=config.FEATURE_NAMES)
        results = {}
        for name, pipe in self.pipelines.items():
            prob = float(pipe.predict_proba(X)[0, 1])
            explanation = self.explainers[name].explain_one(X)
            results[name] = {
                "model": config.MODEL_LABELS[name],
                "probability": prob,
                "predicted_class": int(prob >= 0.5),
                "predicted_label": config.CLASS_NAMES[int(prob >= 0.5)],
                "risk_level": risk_level(prob),
                "explanation": explanation,
            }
        primary = results[self.primary]
        agree = len({r["predicted_class"] for r in results.values()}) == 1
        return {
            "inputs": values,
            "primary_model": self.primary,
            "risk_level": primary["risk_level"],
            "probability": primary["probability"],
            "predicted_label": primary["predicted_label"],
            "models_agree": agree,
            "results": results,
            "disclaimer": "Educational decision-support prototype. Not an official flood warning.",
        }


@lru_cache(maxsize=1)
def get_predictor() -> FloodRiskPredictor:
    return FloodRiskPredictor()
