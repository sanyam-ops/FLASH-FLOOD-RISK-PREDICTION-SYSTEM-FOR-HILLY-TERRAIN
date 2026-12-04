"""Create and execute the two project notebooks (python scripts/build_notebooks.py)."""
from pathlib import Path

import nbformat as nbf
from nbconvert.preprocessors import ExecutePreprocessor

ROOT = Path(__file__).resolve().parents[1]
NB = ROOT / "notebooks"
SETUP = """import sys, warnings
from pathlib import Path
ROOT = Path.cwd().parent if Path.cwd().name == "notebooks" else Path.cwd()
sys.path.insert(0, str(ROOT))
warnings.filterwarnings("ignore")
import os; os.chdir(ROOT)
import numpy as np, pandas as pd, matplotlib.pyplot as plt, seaborn as sns
import config
sns.set_theme(style="whitegrid")
pd.set_option("display.width", 160)"""

def md(s): return nbf.v4.new_markdown_cell(s)
def code(s): return nbf.v4.new_code_cell(s)

eda = [
    md("# 01 · Data exploration\nReal labelled dataset: 125 watersheds of the Aburrá Valley (Colombian Andes), "
       "Zenodo DOI 10.5281/zenodo.22099657, CC BY 4.0. Label `Clasif`: 1 = flashy (documented flash flood events 2012–2022), 0 = randomly selected non-flashy watershed."),
    code(SETUP),
    md("## Load and validate the original file"),
    code("from src import data_loader\nraw = data_loader.load_raw()\nprint(raw.shape)\ndata_loader.validate_raw(raw)"),
    code("raw.head()"),
    md("## Clean (English names, dtypes, duplicates)"),
    code("df = data_loader.clean(raw)\ndf[[config.ID_COL] + config.FEATURE_NAMES + [config.TARGET]].head()"),
    code("df.info()"),
    md("## Numerical vs categorical\nAll 54 predictors are numerical (continuous or counts). The only categorical column is the ID, which is dropped. The target is binary."),
    code("df[config.FEATURE_NAMES].describe().T.round(2)"),
    md("## Missing values and duplicates"),
    code("print('missing:', int(df.isna().sum().sum()), '| duplicate rows:', int(df.duplicated().sum()))"),
    md("## Class balance"),
    code("ax = df[config.TARGET].map({0: 'Non-flashy', 1: 'Flashy'}).value_counts().plot.bar(color=['#e07a1f', '#1a9e8f'])\nax.set_ylabel('watersheds'); plt.show()"),
    md("## Distributions by class"),
    code("fig, axes = plt.subplots(4, 4, figsize=(15, 12))\nfor ax, f in zip(axes.ravel(), config.FEATURE_NAMES):\n    sns.histplot(data=df, x=f, hue=config.TARGET, ax=ax, bins=15, element='step', legend=False)\nplt.tight_layout(); plt.show()"),
    md("## Outliers (IQR rule) and box plots"),
    code("pd.Series(data_loader.iqr_outlier_counts(df, config.FEATURE_NAMES)).sort_values(ascending=False)"),
    code("fig, ax = plt.subplots(figsize=(14, 4))\nz = (df[config.FEATURE_NAMES] - df[config.FEATURE_NAMES].mean()) / df[config.FEATURE_NAMES].std()\nsns.boxplot(data=z, ax=ax); ax.tick_params(axis='x', rotation=70); ax.set_ylabel('z-score'); plt.show()"),
    md("## Correlations"),
    code("corr = df[config.FEATURE_NAMES + [config.TARGET]].corr()\nplt.figure(figsize=(11, 9)); sns.heatmap(corr, cmap='RdBu_r', center=0, annot=True, fmt='.2f', annot_kws={'size': 7}); plt.show()\ncorr[config.TARGET].drop(config.TARGET).sort_values()"),
    md("## PCA (exploration only)"),
    code("from sklearn.decomposition import PCA\nfrom sklearn.preprocessing import StandardScaler\nZ = StandardScaler().fit_transform(df[config.FEATURE_NAMES])\npca = PCA().fit(Z)\nprint(np.round(pca.explained_variance_ratio_[:6], 3), 'cumulative', np.round(pca.explained_variance_ratio_.cumsum()[:6], 3))\nP = pca.transform(Z)\nplt.scatter(P[:, 0], P[:, 1], c=df[config.TARGET], cmap='coolwarm'); plt.xlabel('PC1'); plt.ylabel('PC2'); plt.show()"),
    md("**Observations.** Terrain steepness and ruggedness (channel slope, Melton index, relief, basin slope, HAND) correlate most with the flashy label; "
       "the rainfall statistics correlate weakly, because the watersheds share one regional climate. Area is strongly right-skewed (→ log transform). "
       "PCA was not used for the final models: with 16 interpretable features, keeping original variables preserves explainability."),
]

model = [
    md("# 02 · Model training and evaluation\nThis notebook re-runs the key steps of `train.py` and reads the saved results. "
       "Two models: **Logistic Regression** and **Random Forest**."),
    code(SETUP),
    code("from src import data_loader, evaluation\nfrom src.preprocessing import split\nfrom src.models import build_logistic_regression, build_random_forest, PARAM_GRIDS, tune\n"
         "df = data_loader.load_clean()\nX_train, X_test, y_train, y_test = split(df)\nprint(X_train.shape, X_test.shape, y_train.mean().round(3), y_test.mean().round(3))"),
    md("## The two pipelines\nEach pipeline = feature engineering → median imputation → 1st/99th percentile clipping → (scaling for LR) → model. "
       "Everything is fitted inside CV folds, so there is no leakage."),
    code("build_logistic_regression()"),
    code("build_random_forest()"),
    md("## Hyperparameter grids (GridSearchCV, 5-fold × 3 repeats, ROC-AUC)"),
    code("PARAM_GRIDS"),
    md("## Quick re-tune of Logistic Regression (fast) to show GridSearchCV in action"),
    code("search = tune('logistic_regression', X_train, y_train)\nprint(search.best_params_, round(search.best_score_, 3))\n"
         "pd.DataFrame(search.cv_results_)[['param_model__C', 'param_model__l1_ratio', 'mean_test_score', 'std_test_score']].sort_values('mean_test_score', ascending=False).head()"),
    md("## Saved results from `train.py`"),
    code("import json\nm = json.loads(config.METRICS_FILE.read_text())\nprint('selected:', m['selected_model'], '|', m['selection_rule'])\n"
         "rows = []\nfor n, r in m['models'].items():\n    rows.append({'model': r['label'], 'best_params': r['best_params'],\n"
         "        'cv_auc': f\"{r['cv']['roc_auc']['mean']:.3f} ± {r['cv']['roc_auc']['std']:.3f}\",\n"
         "        'nested_auc': f\"{r['nested_cv']['roc_auc']['mean']:.3f} ± {r['nested_cv']['roc_auc']['std']:.3f}\",\n"
         "        'cv_f1': round(r['cv']['f1']['mean'], 3), 'test_acc': round(r['test']['metrics']['accuracy'], 3),\n"
         "        'test_f1': round(r['test']['metrics']['f1'], 3), 'test_auc': round(r['test']['metrics']['roc_auc'], 3),\n"
         "        'test_auc_95ci': [round(x, 2) for x in r['test']['auc_95ci_bootstrap']]})\npd.DataFrame(rows)"),
    md("## Saved models: confusion matrix and classification report on the held-out test set"),
    code("import joblib\nfrom sklearn.metrics import classification_report, ConfusionMatrixDisplay\n"
         "fig, axes = plt.subplots(1, 2, figsize=(10, 4))\nfor ax, (name, path) in zip(axes, config.MODEL_FILES.items()):\n"
         "    pipe = joblib.load(path); pred = pipe.predict(X_test)\n"
         "    ConfusionMatrixDisplay.from_predictions(y_test, pred, display_labels=config.CLASS_NAMES, ax=ax, colorbar=False, cmap='Blues'); ax.set_title(config.MODEL_LABELS[name])\n"
         "    print(config.MODEL_LABELS[name]); print(classification_report(y_test, pred, target_names=config.CLASS_NAMES))\nplt.show()"),
    md("## ROC and precision–recall curves"),
    code("from IPython.display import Image\nImage(str(config.FIGURES_DIR / 'roc_pr_curves.png'))"),
    md("## Calibration"),
    code("Image(str(config.FIGURES_DIR / 'calibration_curve.png'))"),
    md("## Explainability: L1 coefficients and SHAP"),
    code("pd.DataFrame(m['models']['logistic_regression']['coefficients'])[['label', 'coef', 'odds_ratio']].round(3)"),
    code("Image(str(config.FIGURES_DIR / 'shap_summary_random_forest.png'))"),
    md("## Explain one real test watershed"),
    code("from src.predictor import get_predictor\nrow = df.loc[X_test.index[0]]\nres = get_predictor().predict(row[config.FEATURE_NAMES].to_dict())\n"
         "print('actual:', config.CLASS_NAMES[int(row[config.TARGET])], '| predicted:', res['predicted_label'], round(res['probability'], 3), res['risk_level'])\n"
         "for n, r in res['results'].items():\n    print(r['model'], '->', r['explanation']['summary'])"),
    md("**Conclusion.** Both models reach a nested-CV ROC-AUC of about 0.80. The single 25-watershed test split is harder than average (wide bootstrap interval), "
       "which is why nested CV is reported as the main estimate."),
]

for name, cells in (("01_data_exploration.ipynb", eda), ("02_model_training_and_evaluation.ipynb", model)):
    nb = nbf.v4.new_notebook(); nb.cells = cells
    nb.metadata["kernelspec"] = {"name": "python3", "display_name": "Python 3", "language": "python"}
    ExecutePreprocessor(timeout=600, kernel_name="python3").preprocess(nb, {"metadata": {"path": str(NB)}})
    nbf.write(nb, NB / name)
    print("wrote", name)
