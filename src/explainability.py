"""Unit III: explainable AI (SHAP + LIME) for the deployed classifier.

Both explainers work on the 11 *raw* input features, so explanations speak
the user's language ("slope", "rainfall intensity") instead of scaled or
one-hot columns. Categorical inputs are integer-coded for the explainers and
decoded back to strings before every call to the real model pipeline, so the
attributions are computed from the actual saved model, not from hand-written
rules.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import shap
from lime.lime_tabular import LimeTabularExplainer

from config import CATEGORICAL_FEATURES, CATEGORY_VALUES, FEATURE_META, INPUT_FEATURES, RANDOM_STATE, RISK_LABELS

CAT_IDX = [INPUT_FEATURES.index(c) for c in CATEGORICAL_FEATURES]


def encode_raw(X: pd.DataFrame) -> np.ndarray:
    Z = X[INPUT_FEATURES].copy()
    for c in CATEGORICAL_FEATURES:
        Z[c] = Z[c].map({v: i for i, v in enumerate(CATEGORY_VALUES[c])})
    return Z.astype(float).to_numpy()


def decode_raw(Z: np.ndarray) -> pd.DataFrame:
    df = pd.DataFrame(np.asarray(Z, dtype=float), columns=INPUT_FEATURES)
    for c in CATEGORICAL_FEATURES:
        vals = CATEGORY_VALUES[c]
        df[c] = [vals[int(np.clip(round(v), 0, len(vals) - 1))] for v in df[c]]
    return df


def make_proba_fn(model):
    def f(Z):
        return model.predict_proba(decode_raw(Z))
    return f


class FloodExplainer:
    """Wraps SHAP (permutation, model-agnostic) and LIME for one fitted model."""

    def __init__(self, model, background: pd.DataFrame, lime_train: pd.DataFrame, n_background: int = 60):
        self.model = model
        self.proba_fn = make_proba_fn(model)
        bg = encode_raw(background.dropna())
        rng = np.random.default_rng(RANDOM_STATE)
        bg = bg[rng.choice(len(bg), min(n_background, len(bg)), replace=False)]
        self.background = bg
        self.masker = shap.maskers.Independent(bg, max_samples=len(bg))
        self.shap_explainer = shap.PermutationExplainer(self.proba_fn, self.masker, feature_names=INPUT_FEATURES,
                                                        seed=RANDOM_STATE)
        lt = encode_raw(lime_train.dropna())
        self.lime_explainer = LimeTabularExplainer(
            lt, feature_names=INPUT_FEATURES, class_names=RISK_LABELS, categorical_features=CAT_IDX,
            categorical_names={i: CATEGORY_VALUES[c] for i, c in zip(CAT_IDX, CATEGORICAL_FEATURES)},
            discretize_continuous=True, random_state=RANDOM_STATE, mode="classification")

    # ---- SHAP ----------------------------------------------------------------
    def shap_values(self, X: pd.DataFrame, max_evals: int = 2 * len(INPUT_FEATURES) + 1):
        """Returns array (n, n_features, n_classes) and base values (n, n_classes)."""
        Z = encode_raw(X)
        ex = self.shap_explainer(Z, max_evals=max(max_evals, 2 * len(INPUT_FEATURES) + 1), silent=True)
        return np.asarray(ex.values), np.asarray(ex.base_values)

    def explain_shap(self, x: pd.DataFrame, class_idx: int):
        vals, base = self.shap_values(x, max_evals=10 * len(INPUT_FEATURES))
        v = vals[0, :, class_idx]
        contribs = [{"feature": f, "label": FEATURE_META[f]["label"], "value": _fmt_value(f, x.iloc[0][f]),
                     "shap": round(float(s), 4)} for f, s in zip(INPUT_FEATURES, v)]
        contribs.sort(key=lambda d: abs(d["shap"]), reverse=True)
        return {"base_value": round(float(base[0, class_idx]), 4), "contributions": contribs,
                "class": RISK_LABELS[class_idx]}

    # ---- LIME ----------------------------------------------------------------
    def explain_lime(self, x: pd.DataFrame, class_idx: int, num_samples: int = 1500):
        z = encode_raw(x)[0]
        exp = self.lime_explainer.explain_instance(z, self.proba_fn, labels=(class_idx,),
                                                   num_features=len(INPUT_FEATURES), num_samples=num_samples)
        rules = [{"rule": r, "weight": round(float(w), 4)} for r, w in exp.as_list(label=class_idx)]
        return {"class": RISK_LABELS[class_idx], "rules": rules,
                "intercept": round(float(exp.intercept[class_idx]), 4),
                "local_prediction": round(float(exp.local_pred[0]), 4) if exp.local_pred is not None else None,
                "score": round(float(exp.score), 4)}


def _fmt_value(feature, v):
    if feature in CATEGORICAL_FEATURES:
        return str(v)
    unit = FEATURE_META[feature]["unit"]
    return f"{float(v):g} {unit}".strip()


def fmt_prob(p: float) -> str:
    """Percent string that never rounds a probability to a misleading 0% or 100%."""
    if p > 0.995:
        return ">99%"
    if p < 0.005:
        return "<1%"
    return f"{p:.0%}"


def narrative(shap_expl: dict, proba: dict, top_k: int = 3) -> str:
    """Turns the SHAP attributions of the actual model into a sentence."""
    cls = shap_expl["class"]
    contribs = shap_expl["contributions"]
    ups = [c for c in contribs if c["shap"] > 0.005][:top_k]
    downs = [c for c in contribs if c["shap"] < -0.005][:2]

    def lst(items):
        parts = [f"{c['label'].lower()} ({c['value']}, {c['shap']:+.2f})" for c in items]
        return parts[0] if len(parts) == 1 else ", ".join(parts[:-1]) + " and " + parts[-1]

    s = f"The model predicts {cls} risk with probability {fmt_prob(proba[cls])}. "
    if ups:
        s += f"The factors that pushed the prediction most towards {cls} were {lst(ups)}. "
    if downs:
        s += f"Pulling it away from {cls}: {lst(downs)}. "
    s += ("Numbers in brackets are SHAP contributions to the predicted-class probability, "
          f"relative to an average site baseline of {shap_expl['base_value']:.2f}.")
    return s
