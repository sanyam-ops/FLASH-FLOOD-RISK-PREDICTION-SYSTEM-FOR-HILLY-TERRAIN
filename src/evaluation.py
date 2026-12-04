"""Evaluation helpers: metrics, curves, cross-validation, calibration."""
from __future__ import annotations

import numpy as np
from sklearn.base import clone
from sklearn.calibration import calibration_curve
from sklearn.metrics import (accuracy_score, average_precision_score, brier_score_loss,
                             classification_report, confusion_matrix, f1_score,
                             precision_recall_curve, precision_score, recall_score,
                             roc_auc_score, roc_curve)
from sklearn.model_selection import RepeatedStratifiedKFold, cross_validate

import config

CV_SCORING = {
    "accuracy": "accuracy", "precision": "precision", "recall": "recall",
    "f1": "f1", "roc_auc": "roc_auc", "average_precision": "average_precision",
}


def classification_metrics(y_true, y_pred, y_prob) -> dict:
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "f1": float(f1_score(y_true, y_pred, zero_division=0)),
        "roc_auc": float(roc_auc_score(y_true, y_prob)),
        "average_precision": float(average_precision_score(y_true, y_prob)),
        "brier": float(brier_score_loss(y_true, y_prob)),
    }


def curves(y_true, y_prob) -> dict:
    fpr, tpr, _ = roc_curve(y_true, y_prob)
    prec, rec, _ = precision_recall_curve(y_true, y_prob)
    return {
        "roc": {"fpr": np.round(fpr, 4).tolist(), "tpr": np.round(tpr, 4).tolist()},
        "pr": {"precision": np.round(prec, 4).tolist(), "recall": np.round(rec, 4).tolist()},
    }


def full_report(y_true, y_pred, y_prob) -> dict:
    cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
    return {
        "metrics": classification_metrics(y_true, y_pred, y_prob),
        "confusion_matrix": cm.tolist(),
        "classification_report": classification_report(
            y_true, y_pred, target_names=config.CLASS_NAMES, output_dict=True, zero_division=0),
        "curves": curves(y_true, y_prob),
    }


def repeated_cv(estimator, X, y, n_repeats=config.CV_REPEATS) -> dict:
    """Repeated stratified 5-fold CV on the training split: mean and std of each metric."""
    cv = RepeatedStratifiedKFold(n_splits=config.CV_FOLDS, n_repeats=n_repeats,
                                 random_state=config.RANDOM_STATE + 1)
    res = cross_validate(clone(estimator), X, y, cv=cv, scoring=CV_SCORING, n_jobs=-1)
    out = {}
    for k in CV_SCORING:
        vals = res[f"test_{k}"]
        out[k] = {"mean": float(np.mean(vals)), "std": float(np.std(vals)),
                  "folds": np.round(vals, 4).tolist()}
    return out


def out_of_fold_probabilities(estimator, X, y) -> np.ndarray:
    """Out-of-fold predicted probabilities (one 5-fold pass) for calibration analysis."""
    from sklearn.model_selection import StratifiedKFold, cross_val_predict
    cv = StratifiedKFold(n_splits=config.CV_FOLDS, shuffle=True, random_state=config.RANDOM_STATE)
    return cross_val_predict(clone(estimator), X, y, cv=cv, method="predict_proba", n_jobs=-1)[:, 1]


def calibration(y_true, y_prob, n_bins=5) -> dict:
    frac_pos, mean_pred = calibration_curve(y_true, y_prob, n_bins=n_bins, strategy="quantile")
    return {"mean_predicted": np.round(mean_pred, 4).tolist(),
            "fraction_positive": np.round(frac_pos, 4).tolist(),
            "brier": float(brier_score_loss(y_true, y_prob))}


def bootstrap_auc_ci(y_true, y_prob, n_boot=2000, seed=config.RANDOM_STATE) -> list:
    """95% bootstrap confidence interval of test ROC-AUC (small test set => wide)."""
    rng = np.random.default_rng(seed)
    y_true = np.asarray(y_true)
    y_prob = np.asarray(y_prob)
    aucs = []
    n = len(y_true)
    for _ in range(n_boot):
        idx = rng.integers(0, n, n)
        if len(np.unique(y_true[idx])) < 2:
            continue
        aucs.append(roc_auc_score(y_true[idx], y_prob[idx]))
    return [float(np.percentile(aucs, 2.5)), float(np.percentile(aucs, 97.5))]


def risk_level(probability: float) -> str:
    for lo, hi, name in config.RISK_BANDS:
        if lo <= probability < hi:
            return name
    return config.RISK_BANDS[-1][2]


def repeated_holdout(estimator, X, y, n_splits: int = 100, test_size: float = config.TEST_SIZE) -> dict:
    """Split-sensitivity check: refit the (already tuned) pipeline on 100 random
    stratified 80/20 splits of all data and score each 20 % test part.
    Hyperparameters were tuned on the main training split, which overlaps these
    test parts, so this is slightly optimistic; it is used only to show how much
    a single 25-watershed test score can vary from split to split."""
    from sklearn.model_selection import StratifiedShuffleSplit
    cv = StratifiedShuffleSplit(n_splits=n_splits, test_size=test_size, random_state=config.RANDOM_STATE + 3)
    res = cross_validate(clone(estimator), X, y, cv=cv, scoring={"roc_auc": "roc_auc", "accuracy": "accuracy"}, n_jobs=-1)
    out = {}
    for k in ("roc_auc", "accuracy"):
        v = res[f"test_{k}"]
        out[k] = {"mean": float(np.mean(v)), "std": float(np.std(v)),
                  "p05": float(np.percentile(v, 5)), "p50": float(np.percentile(v, 50)), "p95": float(np.percentile(v, 95)),
                  "values": np.round(v, 4).tolist()}
    return out
