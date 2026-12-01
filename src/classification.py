"""Unit II: base classifiers, each wrapped in a leak-free imblearn pipeline
(preprocessing -> SMOTE -> model). SMOTE runs only during fit, so validation
and test rows are never resampled."""
from __future__ import annotations

from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline as ImbPipeline
from sklearn.calibration import CalibratedClassifierCV
from sklearn.linear_model import LogisticRegression, Perceptron
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier

from config import RANDOM_STATE
from src.preprocessing import build_preprocessor


def build_pipeline(estimator, scaler="standard", smote=True, extra_steps=None):
    steps = list(build_preprocessor(scaler).steps)  # flattened: imblearn forbids nested pipelines
    if smote:
        steps.append(("smote", SMOTE(random_state=RANDOM_STATE)))
    for s in extra_steps or []:
        steps.append(s)
    steps.append(("model", estimator))
    return ImbPipeline(steps)


# name -> (estimator, scaler, short description)
def base_classifiers():
    return {
        "Perceptron": (Perceptron(max_iter=2000, eta0=0.1, penalty="l2", alpha=1e-4, random_state=RANDOM_STATE),
                       "standard", "Single-layer linear classifier trained with the perceptron rule (one-vs-rest)."),
        "Logistic Regression": (LogisticRegression(max_iter=3000, C=1.0),
                                "standard", "Multinomial logistic regression with L2 penalty."),
        "K-Nearest Neighbors": (KNeighborsClassifier(n_neighbors=15, weights="distance"),
                                "minmax", "Distance-weighted 15-NN on MinMax-scaled features."),
        "Decision Tree": (DecisionTreeClassifier(max_depth=8, min_samples_leaf=5, random_state=RANDOM_STATE),
                          "standard", "CART tree limited to depth 8 to control over-fitting."),
        "Support Vector Machine": (CalibratedClassifierCV(SVC(kernel="rbf", C=3.0, gamma="scale"), method="sigmoid",
                                                          cv=5, ensemble=False),
                                   "standard", "RBF-kernel SVM; probabilities via 5-fold Platt (sigmoid) scaling."),
        "Naive Bayes": (GaussianNB(), "standard", "Gaussian Naive Bayes (assumes conditional independence)."),
    }
