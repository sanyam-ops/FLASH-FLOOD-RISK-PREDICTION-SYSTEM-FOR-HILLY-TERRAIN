"""Unit III: ensemble classifiers and hyper-parameter search spaces."""
from __future__ import annotations

from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import (AdaBoostClassifier, BaggingClassifier, GradientBoostingClassifier,
                              RandomForestClassifier, StackingClassifier)
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier
from xgboost import XGBClassifier

from config import RANDOM_STATE


def ensemble_classifiers():
    rs = RANDOM_STATE
    stack = StackingClassifier(
        estimators=[
            ("rf", RandomForestClassifier(n_estimators=200, min_samples_leaf=2, random_state=rs, n_jobs=1)),
            ("gb", GradientBoostingClassifier(n_estimators=150, max_depth=3, random_state=rs)),
            ("svm", CalibratedClassifierCV(SVC(C=3.0), method="sigmoid", cv=5, ensemble=False)),
            ("lr", LogisticRegression(max_iter=3000)),
        ],
        final_estimator=LogisticRegression(max_iter=3000), cv=5, stack_method="predict_proba", n_jobs=1,
    )
    return {
        "Bagging (Decision Trees)": (BaggingClassifier(DecisionTreeClassifier(random_state=rs), n_estimators=150,
                                                       random_state=rs, n_jobs=1),
                                     "bagging", "Bootstrap aggregation of 150 full-depth CART trees."),
        "Random Forest": (RandomForestClassifier(n_estimators=300, min_samples_leaf=2, random_state=rs, n_jobs=1),
                          "bagging", "Bagging + random feature sub-spaces (300 trees)."),
        "AdaBoost": (AdaBoostClassifier(DecisionTreeClassifier(max_depth=2), n_estimators=200, learning_rate=0.5,
                                        random_state=rs),
                     "boosting", "SAMME AdaBoost over depth-2 trees."),
        "Gradient Boosting": (GradientBoostingClassifier(n_estimators=200, max_depth=3, learning_rate=0.1,
                                                         random_state=rs),
                              "boosting", "Friedman gradient boosting, 200 depth-3 trees."),
        "XGBoost": (XGBClassifier(n_estimators=300, max_depth=4, learning_rate=0.08, subsample=0.9,
                                  colsample_bytree=0.9, eval_metric="mlogloss", random_state=rs, n_jobs=1),
                    "boosting", "Regularised gradient boosting (XGBoost hist)."),
        "Stacking": (stack, "stacking", "RF + GB + SVM + LR base learners, logistic-regression meta-learner."),
    }


GRID_RF = {
    "model__n_estimators": [150, 300],
    "model__max_depth": [None, 12, 20],
    "model__min_samples_leaf": [1, 3],
    "model__max_features": ["sqrt", 0.5],
}

RANDOM_GB = {
    "model__n_estimators": [100, 150, 200, 250, 300],
    "model__learning_rate": [0.02, 0.05, 0.08, 0.1, 0.15, 0.2],
    "model__max_depth": [2, 3, 4, 5],
    "model__subsample": [0.6, 0.7, 0.8, 0.9, 1.0],
    "model__min_samples_leaf": [1, 3, 5, 10, 20],
}


def optuna_xgb_space(trial):
    return {
        "n_estimators": trial.suggest_int("n_estimators", 100, 600, step=50),
        "max_depth": trial.suggest_int("max_depth", 2, 8),
        "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.3, log=True),
        "subsample": trial.suggest_float("subsample", 0.5, 1.0),
        "colsample_bytree": trial.suggest_float("colsample_bytree", 0.5, 1.0),
        "min_child_weight": trial.suggest_float("min_child_weight", 0.5, 10, log=True),
        "reg_lambda": trial.suggest_float("reg_lambda", 1e-3, 10, log=True),
        "gamma": trial.suggest_float("gamma", 1e-4, 2.0, log=True),
    }
