"""Reproducible training script.

    python train.py

Steps: load + validate raw data -> clean -> stratified split -> tune both models
with GridSearchCV (training split only) -> repeated CV -> held-out test evaluation
-> explainability -> save pipelines, metrics, figures and metadata.
"""
from __future__ import annotations

import json
import platform
import time
import warnings
from datetime import datetime, timezone

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import seaborn as sns  # noqa: E402
import shap  # noqa: E402
import sklearn  # noqa: E402
from sklearn.decomposition import PCA  # noqa: E402
from sklearn.ensemble import RandomForestClassifier  # noqa: E402
from sklearn.impute import SimpleImputer  # noqa: E402
from sklearn.inspection import permutation_importance  # noqa: E402
from sklearn.linear_model import LogisticRegression  # noqa: E402
from sklearn.metrics import ConfusionMatrixDisplay  # noqa: E402
from sklearn.model_selection import RepeatedStratifiedKFold, cross_val_score  # noqa: E402
from sklearn.pipeline import make_pipeline  # noqa: E402
from sklearn.preprocessing import MinMaxScaler, StandardScaler  # noqa: E402

import config  # noqa: E402
from src import data_loader, evaluation  # noqa: E402
from src.explainability import ModelExplainer  # noqa: E402
from src.feature_engineering import engineered_feature_names, pretty_name  # noqa: E402
from src.models import BUILDERS, PARAM_GRIDS, nested_cv, tune  # noqa: E402
from src.preprocessing import split, transform_until_model  # noqa: E402

warnings.filterwarnings("ignore", category=FutureWarning)
sns.set_theme(style="whitegrid", context="notebook")
NAVY, TEAL, ORANGE = "#14213d", "#1a9e8f", "#e07a1f"


def save_fig(fig, name):
    path = config.FIGURES_DIR / name
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return path.name


def data_summary(raw_report, df, X_train, X_test, y_train, y_test, fitted_pipes):
    feats = config.FEATURE_NAMES
    desc = df[feats].describe().T
    desc["skew"] = df[feats].skew()
    corr = df[feats + [config.TARGET]].corr().round(3)

    # Preprocessing before/after on the training split (for the Preprocessing page).
    lr_pipe = fitted_pipes["logistic_regression"]
    after_clip = pd.DataFrame(lr_pipe[:-1][:-1].transform(X_train), columns=engineered_feature_names())
    after_scale = transform_until_model(lr_pipe, X_train)
    clip = lr_pipe.named_steps["clip"]
    eng_names = engineered_feature_names()
    engineered_train = lr_pipe.named_steps["engineer"].transform(X_train)
    clipped_counts = {n: int(((engineered_train[n] < lo) | (engineered_train[n] > hi)).sum())
                      for n, lo, hi in zip(eng_names, clip.lo_, clip.hi_)}
    minmax = pd.DataFrame(MinMaxScaler().fit_transform(after_clip), columns=eng_names)

    # PCA (exploration only: 2-D view of standardised features).
    Z = StandardScaler().fit_transform(SimpleImputer(strategy="median").fit_transform(df[feats]))
    pca = PCA(n_components=min(len(feats), 10), random_state=config.RANDOM_STATE).fit(Z)
    coords = pca.transform(Z)[:, :2]

    return {
        "dataset": config.DATASET_INFO,
        "validation": raw_report,
        "rows_after_cleaning": int(len(df)),
        "n_features_available": int(len(config.COLUMN_MAP) - 2),
        "n_features_used": len(feats),
        "class_counts": {config.CLASS_NAMES[k]: int(v) for k, v in df[config.TARGET].value_counts().sort_index().items()},
        "split": {"train": int(len(X_train)), "test": int(len(X_test)),
                  "train_class_counts": {config.CLASS_NAMES[k]: int(v) for k, v in y_train.value_counts().sort_index().items()},
                  "test_class_counts": {config.CLASS_NAMES[k]: int(v) for k, v in y_test.value_counts().sort_index().items()}},
        "missing_by_column": {c: int(v) for c, v in df[feats].isna().sum().items()},
        "describe": {c: {k: round(float(v), 4) for k, v in row.items()} for c, row in desc.iterrows()},
        "correlation": {"columns": list(corr.columns), "matrix": corr.values.tolist()},
        "target_correlation": {c: float(corr.loc[c, config.TARGET]) for c in feats},
        "iqr_outliers": data_loader.iqr_outlier_counts(df, feats),
        "preprocessing": {
            "clip_bounds": {n: [round(float(lo), 4), round(float(hi), 4)] for n, lo, hi in zip(eng_names, clip.lo_, clip.hi_)},
            "values_clipped_train": clipped_counts,
            "scaler_mean": dict(zip(eng_names, np.round(lr_pipe.named_steps["scale"].mean_, 4).tolist())),
            "scaler_std": dict(zip(eng_names, np.round(lr_pipe.named_steps["scale"].scale_, 4).tolist())),
            "before_after": {n: {
                "raw": np.round(engineered_train[n].values, 4).tolist(),
                "clipped": np.round(after_clip[n].values, 4).tolist(),
                "standardised": np.round(after_scale[n].values, 4).tolist(),
                "minmax": np.round(minmax[n].values, 4).tolist(),
            } for n in eng_names},
        },
        "pca": {
            "explained_variance_ratio": np.round(pca.explained_variance_ratio_, 4).tolist(),
            "points": [{"x": round(float(a), 3), "y": round(float(b), 3), "label": int(l), "id": i}
                       for (a, b), l, i in zip(coords, df[config.TARGET], df[config.ID_COL])],
        },
    }


def feature_set_check(df):
    """Justify the 16-feature subset: compare CV ROC-AUC with all 54 features."""
    all_feats = [c for c in df.columns if c not in (config.ID_COL, config.TARGET)]
    y = df[config.TARGET]
    cv = RepeatedStratifiedKFold(n_splits=5, n_repeats=5, random_state=7)
    out = {}
    for label, cols in (("all_54_features", all_feats), ("selected_16_features", config.FEATURE_NAMES)):
        lr = make_pipeline(SimpleImputer(strategy="median"), StandardScaler(),
                           LogisticRegression(C=0.3, class_weight="balanced", max_iter=5000))
        rf = make_pipeline(SimpleImputer(strategy="median"),
                           RandomForestClassifier(n_estimators=300, class_weight="balanced", random_state=0))
        out[label] = {
            "n_features": len(cols),
            "logistic_regression_auc": float(cross_val_score(lr, df[cols], y, cv=cv, scoring="roc_auc").mean()),
            "random_forest_auc": float(cross_val_score(rf, df[cols], y, cv=cv, scoring="roc_auc", n_jobs=-1).mean()),
        }
    return out


def make_figures(df, results, test_probs, y_test, shap_rf, X_train_t):
    figs = {}
    feats = config.FEATURE_NAMES

    fig, ax = plt.subplots(figsize=(11, 9))
    sns.heatmap(df[feats + [config.TARGET]].corr(), cmap="RdBu_r", center=0, annot=True, fmt=".2f",
                annot_kws={"size": 7}, ax=ax, cbar_kws={"shrink": 0.7})
    ax.set_title("Pearson correlation: 16 input features and the flashy label")
    figs["correlation"] = save_fig(fig, "correlation_heatmap.png")

    fig, axes = plt.subplots(4, 4, figsize=(15, 12))
    for ax, f in zip(axes.ravel(), feats):
        sns.histplot(data=df, x=f, hue=config.TARGET, bins=15, ax=ax, palette=[TEAL, ORANGE],
                     element="step", stat="count", common_norm=False, legend=False)
        ax.set_title(pretty_name(f), fontsize=10)
        ax.set_xlabel("")
    fig.suptitle("Feature distributions by class (teal = non-flashy, orange = flashy)")
    fig.tight_layout()
    figs["distributions"] = save_fig(fig, "feature_distributions.png")

    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    for ax, (name, r) in zip(axes, results.items()):
        cm = np.array(r["test"]["confusion_matrix"])
        ConfusionMatrixDisplay(cm, display_labels=config.CLASS_NAMES).plot(ax=ax, cmap="Blues", colorbar=False)
        ax.set_title(f"{config.MODEL_LABELS[name]} (test set)")
    figs["confusion"] = save_fig(fig, "confusion_matrices.png")

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
    for (name, r), color in zip(results.items(), [NAVY, TEAL]):
        c = r["test"]["curves"]
        m = r["test"]["metrics"]
        axes[0].plot(c["roc"]["fpr"], c["roc"]["tpr"], color=color, lw=2,
                     label=f"{config.MODEL_LABELS[name]} (AUC = {m['roc_auc']:.3f})")
        axes[1].plot(c["pr"]["recall"], c["pr"]["precision"], color=color, lw=2,
                     label=f"{config.MODEL_LABELS[name]} (AP = {m['average_precision']:.3f})")
    axes[0].plot([0, 1], [0, 1], "--", color="grey", lw=1)
    axes[0].set(xlabel="False positive rate", ylabel="True positive rate", title="ROC curve (test set)")
    axes[1].set(xlabel="Recall", ylabel="Precision", title="Precision-recall curve (test set)")
    for ax in axes:
        ax.legend(loc="lower right" if ax is axes[0] else "lower left")
    figs["roc_pr"] = save_fig(fig, "roc_pr_curves.png")

    fig, ax = plt.subplots(figsize=(5, 5))
    for (name, r), color in zip(results.items(), [NAVY, TEAL]):
        cal = r["calibration_oof"]
        ax.plot(cal["mean_predicted"], cal["fraction_positive"], "o-", color=color,
                label=f"{config.MODEL_LABELS[name]} (Brier {cal['brier']:.3f})")
    ax.plot([0, 1], [0, 1], "--", color="grey")
    ax.set(xlabel="Mean predicted probability", ylabel="Observed fraction flashy",
           title="Calibration (out-of-fold, training split)")
    ax.legend()
    figs["calibration"] = save_fig(fig, "calibration_curve.png")

    plt.figure()
    shap.summary_plot(shap_rf, X_train_t, feature_names=[pretty_name(f) for f in X_train_t.columns],
                      show=False, max_display=17)
    fig = plt.gcf()
    fig.suptitle("SHAP summary: Random Forest (training split)", y=1.0)
    figs["shap_summary"] = save_fig(fig, "shap_summary_random_forest.png")

    fig, ax = plt.subplots(figsize=(8, 5))
    metrics = ["accuracy", "precision", "recall", "f1", "roc_auc"]
    w = 0.38
    xs = np.arange(len(metrics))
    for i, ((name, r), color) in enumerate(zip(results.items(), [NAVY, TEAL])):
        means = [r["cv"][m]["mean"] for m in metrics]
        stds = [r["cv"][m]["std"] for m in metrics]
        ax.bar(xs + (i - 0.5) * w, means, w, yerr=stds, color=color, label=config.MODEL_LABELS[name], capsize=3)
    ax.set_xticks(xs, ["Accuracy", "Precision", "Recall", "F1", "ROC-AUC"])
    ax.set_ylim(0, 1.05)
    ax.set_title("Repeated 5-fold CV on training split (mean ± std, 50 folds)")
    ax.legend()
    figs["cv_comparison"] = save_fig(fig, "cv_comparison.png")
    return figs


def main():
    t0 = time.time()
    for d in (config.DATA_PROCESSED_DIR, config.MODELS_DIR, config.FIGURES_DIR, config.DATABASE_DIR):
        d.mkdir(parents=True, exist_ok=True)

    print("1. Loading and validating raw data ...")
    raw = data_loader.load_raw()
    raw_report = data_loader.validate_raw(raw)
    df = data_loader.clean(raw)
    df.to_csv(config.CLEAN_DATA_FILE, index=False)
    print(f"   {raw_report['rows']} rows, {raw_report['missing_values']} missing, "
          f"{raw_report['duplicate_rows']} duplicates, labels {raw_report['label_counts']}")

    print("2. Stratified 80/20 split ...")
    X_train, X_test, y_train, y_test = split(df)
    df.loc[X_train.index].to_csv(config.TRAIN_FILE, index=False)
    df.loc[X_test.index].to_csv(config.TEST_FILE, index=False)

    results, fitted = {}, {}
    for name in BUILDERS:
        print(f"3. Tuning {config.MODEL_LABELS[name]} with GridSearchCV ...")
        search = tune(name, X_train, y_train)
        best = search.best_estimator_
        fitted[name] = best
        cvres = pd.DataFrame(search.cv_results_).sort_values("rank_test_score")
        top = [{"params": {k.replace("model__", ""): (v if not isinstance(v, (np.generic,)) else v.item())
                           for k, v in p.items()},
                "mean_auc": float(m), "std_auc": float(s)}
               for p, m, s in zip(cvres["params"].head(10), cvres["mean_test_score"].head(10),
                                  cvres["std_test_score"].head(10))]
        print(f"   best params {search.best_params_}  CV AUC {search.best_score_:.3f}")

        print("   repeated CV (5 folds x 10 repeats) ...")
        cv = evaluation.repeated_cv(best, X_train, y_train)
        oof = evaluation.out_of_fold_probabilities(best, X_train, y_train)

        prob = best.predict_proba(X_test)[:, 1]
        pred = (prob >= 0.5).astype(int)
        test = evaluation.full_report(y_test, pred, prob)
        test["auc_95ci_bootstrap"] = evaluation.bootstrap_auc_ci(y_test, prob)
        test["predictions"] = [{"id": i, "actual": int(a), "probability": round(float(p), 4)}
                               for i, a, p in zip(df.loc[X_test.index, config.ID_COL], y_test, prob)]

        print("   nested CV on all 125 watersheds (outer 5x2, inner 5-fold grid search) ...")
        X_all, y_all = df[config.FEATURE_NAMES], df[config.TARGET]
        nested = nested_cv(name, X_all, y_all)
        holdout = evaluation.repeated_holdout(best, X_all, y_all)
        main_auc = evaluation.classification_metrics(y_test, (best.predict_proba(X_test)[:, 1] >= 0.5).astype(int),
                                                     best.predict_proba(X_test)[:, 1])["roc_auc"]
        holdout["main_split_percentile"] = float((np.array(holdout["roc_auc"]["values"]) < main_auc).mean() * 100)

        perm = permutation_importance(best, X_test, y_test, scoring="roc_auc", n_repeats=30,
                                      random_state=config.RANDOM_STATE, n_jobs=-1)
        results[name] = {
            "label": config.MODEL_LABELS[name],
            "best_params": {k.replace("model__", ""): v for k, v in search.best_params_.items()},
            "grid_size": int(len(cvres)),
            "param_grid": {k.replace("model__", ""): v for k, v in PARAM_GRIDS[name].items()},
            "tuning_best_auc": float(search.best_score_),
            "tuning_top10": top,
            "cv": cv,
            "nested_cv": nested,
            "repeated_holdout": holdout,
            "calibration_oof": evaluation.calibration(y_train, oof),
            "test": test,
            "permutation_importance": sorted([
                {"feature": f, "label": pretty_name(f), "mean": float(m), "std": float(s)}
                for f, m, s in zip(config.FEATURE_NAMES, perm.importances_mean, perm.importances_std)
            ], key=lambda d: -d["mean"]),
        }
        joblib.dump(best, config.MODEL_FILES[name])

    print("4. Explainability (SHAP, coefficients) ...")
    explainers = {n: ModelExplainer(n, fitted[n], X_train) for n in fitted}
    for n, ex in explainers.items():
        results[n]["shap_global"] = ex.global_importance(X_train)
    lr = fitted["logistic_regression"].named_steps["model"]
    results["logistic_regression"]["coefficients"] = sorted([
        {"feature": f, "label": pretty_name(f), "coef": float(c), "odds_ratio": float(np.exp(c))}
        for f, c in zip(engineered_feature_names(), lr.coef_[0])], key=lambda d: -abs(d["coef"]))
    results["logistic_regression"]["intercept"] = float(lr.intercept_[0])
    rf = fitted["random_forest"].named_steps["model"]
    results["random_forest"]["gini_importance"] = sorted([
        {"feature": f, "label": pretty_name(f), "importance": float(v)}
        for f, v in zip(engineered_feature_names(), rf.feature_importances_)], key=lambda d: -d["importance"])

    # Model selection: highest mean repeated-CV ROC-AUC on the training split
    # (threshold-free and robust to the mild class imbalance). Test set is NOT used.
    selected = max(results, key=lambda n: results[n]["cv"]["roc_auc"]["mean"])
    print(f"   selected model: {selected}")

    print("5. Feature-set check (all 54 vs selected 16) ...")
    fs_check = feature_set_check(df)

    print("6. Figures ...")
    shap_rf, _, X_train_t = explainers["random_forest"].shap_values(X_train)
    figures = make_figures(df, results, None, y_test, shap_rf, X_train_t)

    summary = data_summary(raw_report, df, X_train, X_test, y_train, y_test, fitted)
    config.DATA_SUMMARY_FILE.write_text(json.dumps(summary, indent=1, default=str))

    test_df = df.loc[X_test.index]
    examples = {}
    for label, cls in (("flashy", 1), ("non_flashy", 0)):
        sub = test_df[test_df[config.TARGET] == cls]
        p = fitted[selected].predict_proba(sub[config.FEATURE_NAMES])[:, 1]
        # most typical correctly-classified example from the TEST split
        idx = int(np.argmax(p)) if cls == 1 else int(np.argmin(p))
        row = sub.iloc[idx]
        examples[label] = {"id": row[config.ID_COL], "actual": config.CLASS_NAMES[cls],
                           "values": {f: round(float(row[f]), 3) for f in config.FEATURE_NAMES}}
    medians = df[config.FEATURE_NAMES].median().round(3).to_dict()

    metrics = {
        "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "selected_model": selected,
        "selection_rule": "Highest mean ROC-AUC in repeated stratified 5-fold CV (10 repeats) on the training split.",
        "models": results,
        "feature_set_check": fs_check,
        "figures": figures,
    }
    config.METRICS_FILE.write_text(json.dumps(metrics, indent=1, default=str))

    metadata = {
        "project": config.APP_TITLE,
        "trained_at": metrics["generated_at"],
        "selected_model": selected,
        "models": {n: {"label": config.MODEL_LABELS[n], "file": config.MODEL_FILES[n].name,
                       "best_params": results[n]["best_params"]} for n in results},
        "features": [{"name": k, "label": l, "unit": u, "group": g, "help": h,
                      "min": float(df[k].min()), "max": float(df[k].max()), "median": float(medians[k]),
                      "limits": list(config.INPUT_LIMITS[k])}
                     for k, l, u, g, h in config.FEATURES],
        "engineered_features": config.ENGINEERED_FEATURES,
        "target": {"name": config.TARGET, "classes": config.CLASS_NAMES},
        "risk_bands": [{"from": lo, "to": min(hi, 1.0), "level": n} for lo, hi, n in config.RISK_BANDS],
        "examples": examples,
        "data": {"rows": int(len(df)), "train": int(len(X_train)), "test": int(len(X_test)),
                 "source_doi": config.DATASET_INFO["doi"]},
        "versions": {"python": platform.python_version(), "scikit-learn": sklearn.__version__,
                     "pandas": pd.__version__, "numpy": np.__version__, "shap": shap.__version__},
        "random_state": config.RANDOM_STATE,
    }
    config.METADATA_FILE.write_text(json.dumps(metadata, indent=1, default=str))

    print("\nSummary")
    for n, r in results.items():
        cvm, tm = r["cv"], r["test"]["metrics"]
        print(f"  {r['label']:<20} CV AUC {cvm['roc_auc']['mean']:.3f}±{cvm['roc_auc']['std']:.3f}  "
              f"CV F1 {cvm['f1']['mean']:.3f} | nested AUC {r['nested_cv']['roc_auc']['mean']:.3f}±{r['nested_cv']['roc_auc']['std']:.3f} | test acc {tm['accuracy']:.3f} F1 {tm['f1']:.3f} "
              f"AUC {tm['roc_auc']:.3f} (pct {r['repeated_holdout']['main_split_percentile']:.0f} of 100 splits, mean {r['repeated_holdout']['roc_auc']['mean']:.3f}) CI {np.round(r['test']['auc_95ci_bootstrap'], 3).tolist()}")
    print(f"  feature-set check: {json.dumps(fs_check)}")
    print(f"Done in {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
