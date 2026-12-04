"""Explainable AI: SHAP explanations for both models, plus plain-language text.

* Random Forest  -> shap.TreeExplainer (exact Tree SHAP). Values are in units of
  predicted probability of the "flashy" class.
* Logistic Regression -> shap.LinearExplainer. Values are in log-odds units.

In both cases: base value + sum(SHAP values) = model output for that watershed,
so each value is that feature's share of pushing the prediction up or down.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import shap

from src.feature_engineering import engineered_feature_names, pretty_name
from src.preprocessing import transform_until_model


def _positive_class(values, expected):
    """Normalise SHAP outputs across versions to the positive class."""
    values = np.asarray(values)
    if values.ndim == 3:            # (n, features, classes)
        values = values[:, :, 1]
    expected = np.asarray(expected).ravel()
    base = float(expected[-1]) if expected.size > 1 else float(expected[0])
    return values, base


class ModelExplainer:
    def __init__(self, name: str, pipeline, background: pd.DataFrame):
        self.name = name
        self.pipeline = pipeline
        self.feature_names = engineered_feature_names()
        bg = transform_until_model(pipeline, background)
        model = pipeline.named_steps["model"]
        if name == "random_forest":
            self.explainer = shap.TreeExplainer(model)
            self.units = "probability"
        else:
            self.explainer = shap.LinearExplainer(model, bg.values)
            self.units = "log-odds"

    def shap_values(self, X: pd.DataFrame):
        Xt = transform_until_model(self.pipeline, X)
        raw = self.explainer.shap_values(Xt.values)
        values, base = _positive_class(raw, self.explainer.expected_value)
        return values, base, Xt

    def explain_one(self, X_row: pd.DataFrame, top_k: int = 6) -> dict:
        values, base, _ = self.shap_values(X_row)
        contrib = values[0]
        # Show the feature values in the user's units (after feature engineering,
        # before clipping/scaling), so "Basin slope = 41.6" means 41.6 %.
        shown = self.pipeline.named_steps["engineer"].transform(X_row)[self.feature_names]
        order = np.argsort(-np.abs(contrib))
        items = [{
            "feature": self.feature_names[i],
            "label": pretty_name(self.feature_names[i]),
            "value": float(shown.iloc[0, i]),
            "shap": float(contrib[i]),
        } for i in order]
        return {"base_value": base, "units": self.units, "contributions": items,
                "summary": summarise(items[:top_k])}

    def global_importance(self, X: pd.DataFrame) -> list[dict]:
        values, _, _ = self.shap_values(X)
        mean_abs = np.abs(values).mean(axis=0)
        order = np.argsort(-mean_abs)
        return [{"feature": self.feature_names[i], "label": pretty_name(self.feature_names[i]),
                 "mean_abs_shap": float(mean_abs[i])} for i in order]


def summarise(items: list[dict]) -> str:
    """Turn the largest SHAP contributions into one or two readable sentences.

    The wording is generated from the sign and size of the actual SHAP values for
    this input; nothing here is fixed text about a particular prediction.
    """
    up = [i["label"] for i in items if i["shap"] > 0][:3]
    down = [i["label"] for i in items if i["shap"] < 0][:3]

    keep_case = ("Melton", "HAND", "TWI")

    def lower_first(name):
        return name if name.startswith(keep_case) else name[0].lower() + name[1:]

    def join(names):
        names = [lower_first(n) for n in names]
        if len(names) == 1:
            return names[0]
        return ", ".join(names[:-1]) + " and " + names[-1]

    parts = []
    if up:
        parts.append(f"{join(up)} pushed the predicted flash flood risk up")
    if down:
        parts.append(f"{'while ' if up else ''}{join(down)} pulled it down")
    if not parts:
        return "No single factor stood out for this input."
    sentence = ", ".join(parts) + "."
    return sentence[0].upper() + sentence[1:]
