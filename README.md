# Flash Flood Risk for Hilly Terrain

**A complete supervised machine-learning web application** that classifies flash-flood risk (Low / Moderate / High / Very High), estimates a flood probability, explains every prediction with SHAP and LIME, and estimates event surface runoff with regression models. It is built around a four-unit B.Tech Supervised Machine Learning syllabus.

> ⚠️ **Educational decision-support prototype.** The models are trained on a clearly labelled **synthetic** dataset (see [Dataset](#dataset-sources-and-licences)). This is **not** an officially validated flood-forecasting or emergency-warning system. Always follow official warnings from meteorological and disaster-management authorities.

---

## Contents
1. [Problem statement](#problem-statement) · 2. [Objectives](#objectives) · 3. [Features](#features) · 4. [System architecture](#system-architecture) · 5. [Dataset](#dataset-sources-and-licences) · 6. [Algorithms](#algorithms-implemented) · 7. [Technologies](#technologies-used) · 8. [Installation](#installation) · 9. [Training](#how-to-train-the-models) · 10. [Running the website](#how-to-run-the-website) · 11. [API](#api-documentation) · 12. [Sample predictions](#sample-predictions) · 13. [Results](#evaluation-results) · 14. [Testing](#testing) · 15. [Project structure](#project-structure) · 16. [Limitations](#limitations) · 17. [Future scope](#future-scope) · 18. [References](#references)

## Problem statement

Flash floods in hilly and mountainous regions rise within minutes to hours of intense rainfall. Steep slopes, saturated or impermeable soils, dense drainage networks, bare or urban land and proximity to stream channels all increase the danger. Given the environmental and geographical parameters of a hill site during a storm, the system must:

* classify flash-flood risk into **Low, Moderate, High or Very High**;
* estimate the **flood probability** P(High or Very High) from a calibration-checked model;
* identify **which factors** drove each prediction;
* estimate **event surface-runoff depth** (mm).

## Objectives

1. Build a documented dataset and a **leak-free** preprocessing pipeline (Unit I).
2. Train and compare six classical classifiers with imbalance-aware metrics (Unit II).
3. Train bagging, boosting and stacking ensembles; tune with Grid, Random and Bayesian search; explain with SHAP and LIME (Unit III).
4. Compare nine regression algorithms for runoff depth (Unit IV).
5. Serve the saved models through a tested Flask website with SQLite prediction history.

## Features

| Page | What it shows |
|---|---|
| **Home** | Project introduction, flash-flood awareness, objectives, key statistics, navigation |
| **Flood Prediction** | Validated input form with example scenarios → real model prediction, class probabilities, flood probability, runoff estimate, SHAP chart + generated explanation, on-demand LIME |
| **Data Explorer** | Raw preview with missing values, descriptive stats, missing-value chart, class balance, per-feature distributions by risk level, categorical breakdowns, correlation heatmap |
| **Data Preprocessing** | Pipeline diagram, cleaning report, imputation before/after, IQR capping before/after, SMOTE before/after, feature engineering, encoding, scaling, PCA, mutual-information feature selection, ablation table |
| **Classification Studio** | Six base classifiers: metrics table (validation/test), comparison chart, confusion matrices, classification reports, ROC and precision-recall curves |
| **Ensemble Learning Studio** | Bagging, Random Forest, AdaBoost, Gradient Boosting, XGBoost, Stacking, compared against the best base model |
| **Hyperparameter Tuning** | GridSearchCV, RandomizedSearchCV and Optuna (TPE) results, best parameters, convergence plots, top-10 tables |
| **Explainable AI Studio** | Global mean-|SHAP| by class, SHAP beeswarm, permutation importance, model-internal importance, local SHAP + LIME for test sites, calibration diagram, model card |
| **Regression Studio** | Nine regressors: MAE, MSE, RMSE, R², CV R², comparison chart, interactive actual-vs-predicted and residual plots |
| **Analytics Dashboard** | KPIs and charts from stored predictions (risk mix, per-day volume, top SHAP drivers) plus model performance |
| **Prediction History** | Paginated SQLite history, risk filter, detail view, delete, clear all, CSV export |
| **About & Documentation** | Objectives, dataset honesty statement, methodology, API reference, limitations, references, developer info |

All pages share a responsive sidebar layout (dark navy / teal theme), loading indicators, error states and empty states. Front-end libraries are vendored in `static/vendor/`, so the site works offline.

## System architecture

```
scripts/train_all.py  (offline, reproducible)
  data_generator → data_loader (validate, clean) → stratified 60/20/20 split
  → Pipeline[SimpleImputer → IQRCapper → FeatureEngineer → OneHot+Scaler → (SMOTE) → model]
  → Units II–IV experiments → models/*.joblib, reports/*.json, reports/figures/*.png

app.py  (Flask)
  src/predictor.py: validate_input → saved pipeline → probabilities → SHAP → narrative; saved regressor → runoff
  src/database.py:  SQLite history, stats, CSV export
  JSON API ◄──── fetch() ──── Jinja2 + Bootstrap 5 + Chart.js pages
```
Details: [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md).

## Dataset sources and licences

**The dataset is synthetic, and is labelled synthetic in every row (`data_origin = "synthetic"`).**

No openly licensed, event-level dataset pairing *observed* flash-flood outcomes with all eleven site parameters was available to this build (it also had no internet access). NASA GPM IMERG (rainfall) and SRTM (elevation) are genuine input sources but need an Earthdata login and carry no flood labels, and stitching unrelated rainfall, terrain and flood tables together would create records that never existed in the same place and time. Instead, `src/data_generator.py` produces 6,000 site-storm records from published hydrological relationships:

* **Runoff (regression target)**: USDA SCS Curve Number method (TR-55), curve numbers by land use × hydrologic soil group, SWAT-style antecedent-moisture and slope adjustments, plus 12 % measurement noise.
* **Risk level (classification target)**: a hazard index of log-runoff, rainfall intensity, slope, drainage density, river proximity and flood history plus Gaussian noise, cut at the 50th/78th/92nd percentiles (≈ 50/28/14/8 % class shares). **The weights are design choices, not empirical estimates.**
* **Data-quality problems injected on purpose**: missing values in 7 columns, impossible sensor values (999 mm/hr, −9999 m …) and 60 duplicate rows.

Model scores therefore show how well each algorithm recovers this generator. **They are not evidence of real-world forecasting skill.** Full generation details, the column dictionary and instructions for swapping in a real CSV: [`docs/DATASET.md`](docs/DATASET.md). The generated data is produced by this project and can be reused freely with it.

## Algorithms implemented

| Unit | Algorithms / techniques |
|---|---|
| I · Preprocessing | pandas EDA, Matplotlib/Seaborn plots, domain validation, duplicate removal, median/mode imputation, IQR outlier capping, feature engineering (5 features), OneHotEncoder, ordinal target encoding (LabelEncoder pitfall shown), StandardScaler, MinMaxScaler, SMOTE, PCA, SelectKBest (mutual information), stratified train/validation/test split |
| II · Classification | Perceptron, Logistic Regression, K-Nearest Neighbours, Decision Tree, Support Vector Machine (RBF), Gaussian Naive Bayes; accuracy, precision, recall, F1, ROC-AUC, confusion matrix, classification report, ROC and PR curves |
| III · Ensembles & XAI | Bagging, Random Forest, AdaBoost, Gradient Boosting, XGBoost, Stacking; GridSearchCV, RandomizedSearchCV, Bayesian optimisation (Optuna TPE); isotonic calibration; SHAP (permutation), LIME, permutation importance, model-internal importance |
| IV · Regression | Linear, RANSAC, Polynomial (degree 2), Ridge, Lasso, ElasticNet, SVR, Decision Tree, Random Forest regressors; MAE, MSE, RMSE, R², 5-fold CV R² |

## Technologies used

Python 3.13 · scikit-learn 1.9 · imbalanced-learn · XGBoost · Optuna · SHAP · LIME · pandas · NumPy · Matplotlib · Seaborn · Joblib · Flask · SQLite · Bootstrap 5.3 · Bootstrap Icons · Chart.js 4 · pytest · Playwright (front-end checks).

## Installation

Requires **Python 3.11 or newer** (built and tested on 3.13).

```bash
cd flash-flood-risk
python -m venv .venv
# Windows:  .venv\Scripts\activate
# macOS / Linux:
source .venv/bin/activate
pip install --upgrade pip
pip install -r requirements.txt
```

The ZIP already contains trained models and reports, so you can run the website immediately. Retraining is optional.

## How to train the models

```bash
python -m scripts.train_all        # ~20 minutes on 4 CPU cores
```
This regenerates the dataset, trains and evaluates every model, runs the three hyper-parameter searches, calibrates and explains the selected model, and writes:

* `data/raw/`, `data/processed/`: raw and cleaned CSVs and the split indices
* `models/risk_classifier.joblib`, `models/runoff_regressor.joblib` (deployed), `models/classifiers/*`, `models/regressors/*`, `models/explainer_data.joblib`
* `reports/*.json` (all metrics used by the website and the paper), `reports/figures/*.png`, `reports/training_log.txt`

Optional:
```bash
python -m scripts.build_notebooks  # rebuild + execute the six notebooks
python -m scripts.build_paper      # regenerate docs/research_paper/research_paper_draft.md from the reports
```
Random seeds are fixed (`config.RANDOM_STATE = 42`); XGBoost/Optuna results can vary in the last decimal across platforms.

## How to run the website

```bash
python app.py
```
Open <http://127.0.0.1:5000>. Set `PORT=8000` to use another port. The SQLite database (`database/predictions.db`) is created automatically.

## API documentation

| Method | Endpoint | Description |
|---|---|---|
| GET | `/api/health` | Status, deployed model names, training time |
| GET | `/api/schema` | Feature names, labels, units, valid ranges and categories |
| POST | `/api/predict` | Predict risk. Body: the 11 inputs (+ optional `site_name`, `save`). Returns `risk_level`, `probabilities`, `flood_probability`, `runoff_mm`, `shap`, `explanation`, `top_factors`, `history_id` |
| POST | `/api/explain/lime` | LIME explanation for the same body |
| GET | `/api/reports/<name>` | `data_summary`, `preprocessing`, `classification`, `ensemble`, `tuning`, `xai`, `regression`, `model_metadata` |
| GET | `/api/history?limit=&offset=&risk=` | Paginated history |
| GET / DELETE | `/api/history/<id>` | Fetch / delete one record |
| DELETE | `/api/history` | Clear history |
| GET | `/api/history/export.csv` | CSV export |
| GET | `/api/dashboard/stats` | Aggregates for the dashboard |

Validation errors return **HTTP 400** with a per-field message map, e.g.
```json
{"error": "Invalid input", "fields": {"slope_deg": "Slope angle must be between 0 and 75 degrees."}}
```
Example request:
```bash
curl -X POST http://127.0.0.1:5000/api/predict -H "Content-Type: application/json" -d '{
  "rainfall_intensity_mm_hr": 110, "cumulative_rainfall_mm": 260, "slope_deg": 38, "elevation_m": 1900,
  "soil_moisture_pct": 44, "drainage_density_km_km2": 4.2, "distance_from_river_m": 120,
  "temperature_c": 17, "previous_flood_count": 3, "soil_type": "clay", "land_use": "barren", "save": false}'
```

<!-- RESULTS_START -->
## Sample predictions

Outputs of the deployed models (`python -m scripts.sample_predictions`, full JSON in `docs/sample_outputs/`):

| Scenario | Predicted risk | P(Low/Mod/High/VH) | Flood probability | Est. runoff (mm) | Top SHAP drivers |
|---|---|---|---|---|---|
| Cloudburst on steep clay slope | **Very High** | 0.00 / 0.00 / 0.00 / 1.00 | >99% | 275.6 | Cumulative rainfall (event) (+0.41), Rainfall intensity (+0.21), Slope angle (+0.14) |
| Monsoon rain, valley village | **Very High** | 0.00 / 0.00 / 0.01 / 0.99 | >99% | 143.1 | Cumulative rainfall (event) (+0.43), Rainfall intensity (+0.22), Distance from river (+0.18) |
| Moderate shower, grassland hill | **Moderate** | 0.38 / 0.61 / 0.01 / 0.00 | 1% | 14.4 | Cumulative rainfall (event) (+0.29), Land use (-0.06), Distance from river (+0.05) |
| Light rain, forested ridge | **Low** | 1.00 / 0.00 / 0.00 / 0.00 | <1% | 0.0 | Cumulative rainfall (event) (+0.12), Soil type (+0.09), Distance from river (+0.08) |

**Cloudburst on steep clay slope.** The model predicts Very High risk with probability >99%. The factors that pushed the prediction most towards Very High were cumulative rainfall (event) (260 mm, +0.41), rainfall intensity (110 mm/hr, +0.21) and slope angle (38 degrees, +0.14). Numbers in brackets are SHAP contributions to the predicted-class probability, relative to an average site baseline of 0.04.

**Monsoon rain, valley village.** The model predicts Very High risk with probability 99%. The factors that pushed the prediction most towards Very High were cumulative rainfall (event) (180 mm, +0.43), rainfall intensity (55 mm/hr, +0.22) and distance from river (250 m, +0.18). Pulling it away from Very High: slope angle (18 degrees, -0.01) and air temperature (24 °C, -0.01). Numbers in brackets are SHAP contributions to the predicted-class probability, relative to an average site baseline of 0.04.

**Moderate shower, grassland hill.** The model predicts Moderate risk with probability 61%. The factors that pushed the prediction most towards Moderate were cumulative rainfall (event) (70 mm, +0.29), distance from river (800 m, +0.05) and slope angle (20 degrees, +0.02). Pulling it away from Moderate: land use (grassland, -0.06) and soil type (loamy, -0.02). Numbers in brackets are SHAP contributions to the predicted-class probability, relative to an average site baseline of 0.32.

**Light rain, forested ridge.** The model predicts Low risk with probability >99%. The factors that pushed the prediction most towards Low were cumulative rainfall (event) (15 mm, +0.12), soil type (sandy, +0.09) and distance from river (2500 m, +0.08). Numbers in brackets are SHAP contributions to the predicted-class probability, relative to an average site baseline of 0.58.


## Evaluation results

All numbers below are copied by `scripts/build_paper.py` from `reports/*.json` (training run 2026-11-30T15:05:24+00:00). Split: 3600 train / 1200 validation / 1200 test records. **Synthetic data: see limitations.**

**Deployed classifier: Logistic Regression** (uncalibrated), selected by validation macro-F1. Test accuracy **0.806**, macro-F1 **0.766**, ROC-AUC (OvR) **0.954**, Very High recall **0.802**.

### Classifiers

| Model | Val macro-F1 | Test acc. | Test prec. | Test recall | Test macro-F1 | Test ROC-AUC | Test VH recall | 5-fold CV F1 (train) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Perceptron | 0.631 | 0.667 | 0.600 | 0.632 | 0.612 | 0.868 | 0.792 | 0.618 ± 0.019 |
| Logistic Regression | 0.787 | 0.806 | 0.754 | 0.780 | 0.766 | 0.954 | 0.802 | 0.764 ± 0.017 |
| K-Nearest Neighbors | 0.558 | 0.620 | 0.559 | 0.582 | 0.565 | 0.823 | 0.615 | 0.547 ± 0.022 |
| Decision Tree | 0.621 | 0.689 | 0.647 | 0.658 | 0.648 | 0.854 | 0.656 | 0.630 ± 0.023 |
| Support Vector Machine | 0.769 | 0.805 | 0.749 | 0.773 | 0.760 | 0.918 | 0.833 | 0.743 ± 0.021 |
| Naive Bayes | 0.640 | 0.693 | 0.632 | 0.615 | 0.621 | 0.889 | 0.562 | 0.626 ± 0.015 |
| Bagging (Decision Trees) | 0.696 | 0.745 | 0.688 | 0.706 | 0.696 | 0.924 | 0.750 | 0.694 ± 0.019 |
| Random Forest | 0.729 | 0.751 | 0.701 | 0.715 | 0.707 | 0.932 | 0.729 | 0.715 ± 0.020 |
| AdaBoost | 0.760 | 0.759 | 0.727 | 0.711 | 0.713 | 0.889 | 0.615 | 0.742 ± 0.010 |
| Gradient Boosting | 0.746 | 0.785 | 0.735 | 0.741 | 0.737 | 0.943 | 0.729 | 0.731 ± 0.022 |
| XGBoost | 0.759 | 0.795 | 0.741 | 0.745 | 0.743 | 0.948 | 0.740 | 0.741 ± 0.018 |
| Stacking | 0.769 | 0.807 | 0.754 | 0.763 | 0.759 | 0.949 | 0.792 | – |
| Random Forest (Grid-tuned) | 0.722 | 0.761 | 0.717 | 0.728 | 0.721 | 0.932 | 0.740 | 0.718 ± 0.000 |
| Gradient Boosting (Random-tuned) | 0.739 | 0.782 | 0.731 | 0.735 | 0.732 | 0.944 | 0.719 | 0.740 ± 0.000 |
| XGBoost (Bayesian-tuned) | 0.762 | 0.787 | 0.731 | 0.740 | 0.735 | 0.948 | 0.750 | 0.753 ± 0.000 |

**Deployed regressor: Polynomial Regression (deg 2)**, selected by validation RMSE. Test R² **0.9627**, RMSE **9.83 mm**, MAE **5.37 mm**.

### Regressors

| Model | Val RMSE | Test MAE | Test MSE | Test RMSE | Test R² |
| --- | ---: | ---: | ---: | ---: | ---: |
| Linear Regression | 15.48 | 9.27 | 219.2 | 14.80 | 0.9155 |
| RANSAC Regression | 15.57 | 8.87 | 222.9 | 14.93 | 0.9141 |
| Polynomial Regression (deg 2) | 8.91 | 5.37 | 96.7 | 9.83 | 0.9627 |
| Ridge Regression | 15.47 | 9.27 | 219.2 | 14.80 | 0.9155 |
| Lasso Regression | 15.47 | 9.13 | 218.9 | 14.79 | 0.9156 |
| ElasticNet | 16.28 | 9.39 | 246.5 | 15.70 | 0.9049 |
| Support Vector Regression | 14.19 | 6.21 | 223.3 | 14.94 | 0.9139 |
| Decision Tree Regressor | 14.79 | 5.36 | 164.8 | 12.84 | 0.9364 |
| Random Forest Regressor | 13.50 | 4.26 | 110.7 | 10.52 | 0.9573 |

Screenshots of the running application are in `docs/screenshots/`.
<!-- RESULTS_END -->

## Testing

```bash
pytest -q                                    # unit, model, validation and API tests
python app.py &                              # then, with Node.js + Playwright installed:
node tests/e2e/frontend_check.js             # browser checks on all 12 pages + screenshots
```
* `tests/test_data_pipeline.py`: generator reproducibility, SCS-CN maths, schema validation, cleaning, stratified split, **no-leakage check**, IQR capper, feature engineering.
* `tests/test_models.py`: model loading, reproducing reported test macro-F1 from the saved file, API path = direct model call, monotonic sanity check, SHAP additivity, LIME, 13 input-validation cases.
* `tests/test_api.py`: every page renders, every internal link and image resolves, 404/405 handling, predict/history/export/delete/dashboard endpoints.
* `tests/test_dependencies.py`: every package in `requirements.txt` imports.
* `tests/e2e/frontend_check.js`: real Chromium run: no console or network errors, charts rendered, form validation, prediction + LIME, history modal, CSV download, mobile layout without horizontal overflow.

## Project structure

```
flash-flood-risk/
├── app.py                  Flask app (pages + JSON API)
├── config.py               paths, feature schema, ranges, seeds, disclaimer
├── requirements.txt  README.md  .gitignore
├── src/
│   ├── data_generator.py   synthetic physically-informed generator (SCS-CN)
│   ├── data_loader.py      load, schema validation, cleaning
│   ├── preprocessing.py    leak-free pipeline, IQRCapper, split
│   ├── feature_engineering.py
│   ├── classification.py   Unit II models + SMOTE pipelines
│   ├── ensemble.py         Unit III ensembles + search spaces
│   ├── regression.py       Unit IV models
│   ├── explainability.py   SHAP + LIME wrappers, narrative
│   ├── evaluation.py       metrics + figures
│   ├── predictor.py        input validation + inference service
│   ├── database.py         SQLite history
│   └── references.py
├── scripts/  train_all.py · build_notebooks.py · build_paper.py
├── notebooks/  01_data_exploration … 06_regression (executed)
├── data/raw · data/processed
├── models/                 saved Joblib pipelines
├── reports/                JSON results, figures, training log
├── templates/ · static/    12 pages, CSS, JS, vendored libraries
├── database/               SQLite file (created at run time)
├── tests/                  pytest suites + e2e/frontend_check.js
└── docs/                   DATASET.md, ARCHITECTURE.md, research_paper/, screenshots/, sample_outputs/
```

## Limitations

* **Synthetic data**: performance reflects recovery of the generator, not real catchments. No operational accuracy is claimed.
* Hazard-index weights and class thresholds are design choices, not calibrated to observed floods.
* Each record is an isolated site-storm pair; catchment area, rainfall timing and channel hydraulics are not modelled.
* Random (not spatial/temporal) splits, because the synthetic records have no real coordinates or dates.
* Probabilities are only validated against synthetic data; they are not real flood frequencies.
* The runoff regressor learns the SCS-CN equation plus noise; no physical discharge accuracy is claimed.
* SHAP (permutation sampling, 60-site background) and LIME are approximations.
* References were prepared offline; verify them before formal submission.

## Future scope

* Real dataset: GPM IMERG rainfall + SRTM-derived terrain for the places and dates of an observed flash-flood inventory, with matched non-flood events; spatial and temporal validation.
* Catchment-scale features (upstream area, time of concentration), rainfall nowcasts for lead time.
* Map-based interface, user accounts, model monitoring and drift detection.

## References

See the About page or [`docs/research_paper/research_paper_draft.md`](docs/research_paper/research_paper_draft.md#references) for the full list (USDA TR-55, SWAT documentation, SRTM, GPM IMERG, scikit-learn, SMOTE, Random Forests, AdaBoost, Gradient Boosting, XGBoost, Stacking, Optuna, SHAP, LIME, calibration, RANSAC, Ridge, Lasso, ElasticNet and flash-flood ML literature).

## Developer

Cherry, B.Tech Artificial Intelligence & Machine Learning (Third Year). Edit `DEVELOPER` in `config.py` to add institution, roll number and guide.
