"""Unit IV: regression models for event surface-runoff depth (mm)."""
from __future__ import annotations

from sklearn.compose import TransformedTargetRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import ElasticNet, Lasso, LinearRegression, RANSACRegressor, Ridge
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import PolynomialFeatures, StandardScaler
from sklearn.svm import SVR
from sklearn.tree import DecisionTreeRegressor

from config import RANDOM_STATE
from src.preprocessing import build_preprocessor


def build_reg_pipeline(estimator, extra_steps=None):
    steps = list(build_preprocessor("standard").steps) + list(extra_steps or []) + [("model", estimator)]
    return Pipeline(steps)


def regressors():
    rs = RANDOM_STATE
    return {
        "Linear Regression": (build_reg_pipeline(LinearRegression()), "Ordinary least squares."),
        "RANSAC Regression": (build_reg_pipeline(RANSACRegressor(LinearRegression(), min_samples=0.5,
                                                                 residual_threshold=None, max_trials=200,
                                                                 random_state=rs)),
                              "Robust linear fit on consensus inliers (MAD threshold)."),
        "Polynomial Regression (deg 2)": (build_reg_pipeline(
            LinearRegression(), extra_steps=[("poly", PolynomialFeatures(2, include_bias=False))]),
            "Degree-2 polynomial expansion + OLS."),
        "Ridge Regression": (build_reg_pipeline(Ridge(alpha=1.0)), "L2-regularised least squares (alpha=1)."),
        "Lasso Regression": (build_reg_pipeline(Lasso(alpha=0.1, max_iter=20000)),
                             "L1-regularised least squares (alpha=0.1)."),
        "ElasticNet": (build_reg_pipeline(ElasticNet(alpha=0.1, l1_ratio=0.5, max_iter=20000)),
                       "Mixed L1/L2 penalty (alpha=0.1, l1_ratio=0.5)."),
        "Support Vector Regression": (build_reg_pipeline(TransformedTargetRegressor(
            regressor=SVR(kernel="rbf", C=10.0, epsilon=0.05), transformer=StandardScaler())),
            "RBF-kernel SVR, target standardised for numerical stability."),
        "Decision Tree Regressor": (build_reg_pipeline(DecisionTreeRegressor(max_depth=10, min_samples_leaf=4,
                                                                             random_state=rs)),
                                    "CART regression tree (depth 10)."),
        "Random Forest Regressor": (build_reg_pipeline(RandomForestRegressor(n_estimators=300, min_samples_leaf=2,
                                                                             random_state=rs, n_jobs=-1)),
                                    "300-tree random forest."),
    }
