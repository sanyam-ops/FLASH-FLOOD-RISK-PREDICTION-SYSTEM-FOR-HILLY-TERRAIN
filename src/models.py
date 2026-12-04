"""The two supervised models used in this project and their tuning.

1. Logistic Regression - a linear, probabilistic baseline whose coefficients are
   directly interpretable.
2. Random Forest - a bagging ensemble of decision trees that captures non-linear
   effects and interactions.
"""
from __future__ import annotations

from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GridSearchCV, RepeatedStratifiedKFold
from sklearn.pipeline import Pipeline

import config
from src.preprocessing import build_preprocessor


def build_logistic_regression() -> Pipeline:
    return Pipeline(build_preprocessor(scale=True) + [
        ("model", LogisticRegression(
            solver="liblinear", class_weight="balanced", max_iter=5000,
            random_state=config.RANDOM_STATE)),
    ])


def build_random_forest() -> Pipeline:
    return Pipeline(build_preprocessor(scale=False) + [
        ("model", RandomForestClassifier(
            class_weight="balanced", random_state=config.RANDOM_STATE, n_jobs=1)),
    ])


PARAM_GRIDS = {
    "logistic_regression": {
        "model__C": [0.01, 0.03, 0.1, 0.3, 1.0, 3.0, 10.0],
        "model__l1_ratio": [0.0, 1.0],  # 0 = L2 (ridge) penalty, 1 = L1 (lasso) penalty
    },
    "random_forest": {
        "model__n_estimators": [200, 500],
        "model__max_depth": [3, 5, 8, None],
        "model__min_samples_leaf": [1, 3, 5],
        "model__max_features": ["sqrt", 0.5],
    },
}

BUILDERS = {
    "logistic_regression": build_logistic_regression,
    "random_forest": build_random_forest,
}


def tuning_cv():
    """5-fold stratified CV repeated 3 times, used for hyperparameter search."""
    return RepeatedStratifiedKFold(n_splits=config.CV_FOLDS, n_repeats=3, random_state=config.RANDOM_STATE)


def nested_cv(name: str, X, y, outer_repeats: int = 2) -> dict:
    """Nested cross-validation: the grid search runs *inside* every outer
    training fold, so the outer-fold scores are an unbiased estimate of how the
    whole procedure (tuning + fitting) performs on unseen watersheds."""
    import numpy as np
    from sklearn.model_selection import StratifiedKFold, cross_validate

    inner = StratifiedKFold(n_splits=config.CV_FOLDS, shuffle=True, random_state=config.RANDOM_STATE)
    outer = RepeatedStratifiedKFold(n_splits=config.CV_FOLDS, n_repeats=outer_repeats,
                                    random_state=config.RANDOM_STATE + 2)
    search = GridSearchCV(BUILDERS[name](), PARAM_GRIDS[name], scoring="roc_auc", cv=inner, n_jobs=1)
    res = cross_validate(search, X, y, cv=outer, n_jobs=-1,
                         scoring={"roc_auc": "roc_auc", "f1": "f1", "accuracy": "accuracy",
                                  "precision": "precision", "recall": "recall"})
    return {k: {"mean": float(np.mean(res[f"test_{k}"])), "std": float(np.std(res[f"test_{k}"])),
                "folds": np.round(res[f"test_{k}"], 4).tolist()}
            for k in ("roc_auc", "f1", "accuracy", "precision", "recall")}


def tune(name: str, X_train, y_train) -> GridSearchCV:
    """Exhaustive grid search on the training split only, optimising ROC-AUC."""
    search = GridSearchCV(
        BUILDERS[name](), PARAM_GRIDS[name], scoring="roc_auc", cv=tuning_cv(),
        n_jobs=-1, refit=True, return_train_score=True,
    )
    search.fit(X_train, y_train)
    return search
