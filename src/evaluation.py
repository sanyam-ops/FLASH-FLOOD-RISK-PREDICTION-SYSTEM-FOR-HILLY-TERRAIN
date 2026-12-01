"""Metrics and figure helpers shared by all training stages."""
from __future__ import annotations

import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
from sklearn.metrics import (accuracy_score, average_precision_score, balanced_accuracy_score, brier_score_loss,
                             classification_report, confusion_matrix, f1_score, log_loss, mean_absolute_error,
                             mean_squared_error, precision_recall_curve, precision_score, r2_score, recall_score,
                             roc_auc_score, roc_curve)

from config import RISK_LABELS

RISK_COLORS = {"Low": "#0aac23", "Moderate": "#fbb315", "High": "#f18a59", "Very High": "#dc3c3d"}
SERIES = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
INK, INK2, GRID = "#191919", "#666666", "#e7e7e7"


def style_axes(ax):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color("#c2c2c2")
    ax.tick_params(colors=INK2)
    ax.yaxis.label.set_color(INK2)
    ax.xaxis.label.set_color(INK2)
    ax.title.set_color(INK)
    ax.grid(color=GRID, linewidth=0.6)
    ax.set_axisbelow(True)


def _softmax(z):
    z = z - z.max(axis=1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=1, keepdims=True)


def get_scores(model, X):
    """Return (scores, is_probability). Perceptron has no predict_proba, so its
    decision function is softmax-normalised for ranking metrics only."""
    if hasattr(model, "predict_proba"):
        try:
            return model.predict_proba(X), True
        except AttributeError:
            pass
    return _softmax(model.decision_function(X)), False


def _thin(x, y, k=120):
    x, y = np.asarray(x), np.asarray(y)
    if len(x) > k:
        idx = np.unique(np.linspace(0, len(x) - 1, k).astype(int))
        x, y = x[idx], y[idx]
    return [round(float(v), 4) for v in x], [round(float(v), 4) for v in y]


def classification_metrics(model, X, y_true, with_curves=True):
    """y_true: integer-encoded labels 0..3."""
    t0 = time.perf_counter()
    y_pred = model.predict(X)
    scores, is_proba = get_scores(model, X)
    pred_ms = (time.perf_counter() - t0) * 1000
    y_bin = np.eye(len(RISK_LABELS))[y_true]
    out = {
        "accuracy": accuracy_score(y_true, y_pred),
        "balanced_accuracy": balanced_accuracy_score(y_true, y_pred),
        "precision_macro": precision_score(y_true, y_pred, average="macro", zero_division=0),
        "recall_macro": recall_score(y_true, y_pred, average="macro", zero_division=0),
        "f1_macro": f1_score(y_true, y_pred, average="macro"),
        "f1_weighted": f1_score(y_true, y_pred, average="weighted"),
        "roc_auc_ovr_macro": roc_auc_score(y_true, scores, multi_class="ovr", average="macro"),
        "very_high_recall": recall_score(y_true, y_pred, labels=[3], average="macro", zero_division=0),
        "scores_are_probabilities": bool(is_proba),
        "predict_time_ms": pred_ms,
    }
    if is_proba:
        out["log_loss"] = log_loss(y_true, np.clip(scores, 1e-12, 1), labels=list(range(len(RISK_LABELS))))
        out["brier_multiclass"] = float(np.mean(np.sum((scores - y_bin) ** 2, axis=1)))
    out = {k: (round(float(v), 4) if isinstance(v, (float, np.floating)) else v) for k, v in out.items()}
    out["confusion_matrix"] = confusion_matrix(y_true, y_pred, labels=range(len(RISK_LABELS))).tolist()
    out["classification_report"] = classification_report(y_true, y_pred, target_names=RISK_LABELS,
                                                          output_dict=True, zero_division=0)
    if with_curves:
        roc, pr = {}, {}
        for i, lab in enumerate(RISK_LABELS):
            fpr, tpr, _ = roc_curve(y_bin[:, i], scores[:, i])
            fx, fy = _thin(fpr, tpr)
            roc[lab] = {"fpr": fx, "tpr": fy, "auc": round(float(roc_auc_score(y_bin[:, i], scores[:, i])), 4)}
            p, r, _ = precision_recall_curve(y_bin[:, i], scores[:, i])
            rx, py = _thin(r[::-1], p[::-1])
            pr[lab] = {"recall": rx, "precision": py,
                       "ap": round(float(average_precision_score(y_bin[:, i], scores[:, i])), 4)}
        out["roc"] = roc
        out["pr"] = pr
    return out


def severe_probability(proba):
    """P(High) + P(Very High): the 'flood probability' reported by the app."""
    return proba[:, 2] + proba[:, 3]


def calibration_summary(proba, y_true, n_bins=10):
    y_sev = (np.asarray(y_true) >= 2).astype(int)
    p = severe_probability(proba)
    bins = np.linspace(0, 1, n_bins + 1)
    idx = np.clip(np.digitize(p, bins) - 1, 0, n_bins - 1)
    rows, ece = [], 0.0
    for b in range(n_bins):
        m = idx == b
        if m.sum() == 0:
            continue
        conf, acc = p[m].mean(), y_sev[m].mean()
        ece += m.mean() * abs(conf - acc)
        rows.append({"bin": b, "mean_predicted": round(float(conf), 4), "observed_rate": round(float(acc), 4),
                     "count": int(m.sum())})
    return {"severe_brier": round(float(brier_score_loss(y_sev, p)), 4), "severe_ece": round(float(ece), 4),
            "reliability": rows}


def regression_metrics(y_true, y_pred):
    mse = mean_squared_error(y_true, y_pred)
    return {"mae": round(float(mean_absolute_error(y_true, y_pred)), 4), "mse": round(float(mse), 4),
            "rmse": round(float(np.sqrt(mse)), 4), "r2": round(float(r2_score(y_true, y_pred)), 4)}


# ---------------- figures (PNG, used in reports / paper / website) -----------

def save_confusion_png(cm, title, path):
    cm = np.asarray(cm)
    fig, ax = plt.subplots(figsize=(4.6, 3.9), dpi=130)
    norm = cm / cm.sum(axis=1, keepdims=True)
    sns.heatmap(norm, annot=cm, fmt="d", cmap="Blues", cbar=False, xticklabels=RISK_LABELS,
                yticklabels=RISK_LABELS, linewidths=2, linecolor="white", ax=ax, vmin=0, vmax=1)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("Actual")
    ax.set_title(title, fontsize=10)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def save_bar_png(names, values, title, xlabel, path, color=SERIES[0]):
    order = np.argsort(values)
    fig, ax = plt.subplots(figsize=(6.4, 0.38 * len(names) + 1.2), dpi=130)
    ax.barh(np.array(names)[order], np.array(values)[order], color=color, height=0.6)
    for i, v in enumerate(np.array(values)[order]):
        ax.text(v, i, f" {v:.3f}", va="center", fontsize=8, color=INK2)
    ax.set_xlabel(xlabel)
    ax.set_title(title, fontsize=10)
    style_axes(ax)
    ax.grid(axis="y", visible=False)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def save_roc_png(roc, title, path):
    fig, ax = plt.subplots(figsize=(4.8, 4.2), dpi=130)
    for lab, c in RISK_COLORS.items():
        ax.plot(roc[lab]["fpr"], roc[lab]["tpr"], color=c, lw=2, label=f"{lab} (AUC {roc[lab]['auc']:.3f})")
    ax.plot([0, 1], [0, 1], ls="--", color="#c2c2c2", lw=1)
    ax.set_xlabel("False positive rate")
    ax.set_ylabel("True positive rate")
    ax.set_title(title, fontsize=10)
    ax.legend(fontsize=8, frameon=False)
    style_axes(ax)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def save_actual_vs_pred_png(y, p, title, path):
    fig, axes = plt.subplots(1, 2, figsize=(8.4, 3.8), dpi=130)
    ax = axes[0]
    ax.scatter(y, p, s=8, alpha=0.5, color=SERIES[0], edgecolor="none")
    lim = [0, max(np.max(y), np.max(p)) * 1.02]
    ax.plot(lim, lim, ls="--", color="#c2c2c2")
    ax.set_xlabel("Actual runoff (mm)")
    ax.set_ylabel("Predicted runoff (mm)")
    ax.set_title(f"{title}: actual vs predicted", fontsize=9)
    style_axes(ax)
    ax = axes[1]
    ax.scatter(p, np.asarray(y) - np.asarray(p), s=8, alpha=0.5, color=SERIES[1], edgecolor="none")
    ax.axhline(0, ls="--", color="#c2c2c2")
    ax.set_xlabel("Predicted runoff (mm)")
    ax.set_ylabel("Residual (mm)")
    ax.set_title(f"{title}: residuals", fontsize=9)
    style_axes(ax)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)
