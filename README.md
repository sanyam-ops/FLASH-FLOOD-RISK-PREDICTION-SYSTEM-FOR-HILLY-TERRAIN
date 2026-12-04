# Flash Flood Risk for Hilly Terrain

A supervised machine learning web application that estimates whether a mountain watershed is **flash flood-prone**, using **real, openly licensed, labelled data** from 125 watersheds in the Colombian Andes. Two models are trained, tuned, compared and explained: **Logistic Regression** and **Random Forest**. A Flask website serves the saved models, explains every prediction with SHAP, and stores prediction history in SQLite.

> **Educational decision-support prototype.** It is not an officially validated flood warning system and must not be used for emergency decisions.

---

## 1. Problem statement

Flash floods in hilly terrain rise within minutes to a few hours of intense rain. Whether a watershed tends to produce them depends on its terrain (slope, relief, ruggedness), drainage network, soils and rainfall regime. The task here is **binary classification**: given 16 characteristics of a watershed, estimate the probability that it belongs to the *flashy* class (watersheds with documented flash flood events), turn the probability into a risk level, and show which factors drove the estimate.

## 2. Objectives

1. Use real, documented, licensed labelled data from hilly terrain (no synthetic data).
2. Build a leak-free preprocessing pipeline.
3. Train, tune and compare two supervised models.
4. Evaluate honestly: repeated cross-validation, nested cross-validation and a held-out test set.
5. Explain global and individual predictions (SHAP, coefficients, permutation importance).
6. Serve the trained pipelines through a working website with history and CSV export.

## 3. Features of the application

| Section | What it shows |
|---|---|
| **Dashboard** | Project introduction, key numbers, model comparison chart, risk distribution of saved predictions |
| **Dataset** | Source, licence and label definition; quality checks; full data preview with filter; descriptive statistics; per-class distributions; correlations; heatmap; PCA view |
| **Preprocessing** | Pipeline steps, split, class-imbalance handling, feature selection check, before/after charts (raw → clipped → standardised, plus MinMax), clipping bounds |
| **Models & Evaluation** | Both models side by side: tuning results, metrics (repeated CV, nested CV, test), confusion matrices, classification reports, ROC, PR, CV fold spread, calibration |
| **Predict Risk** | 16-field form in four groups (Terrain, Drainage, Soil, Rainfall) with validation; probability and risk level from both models; SHAP bar chart and text explanation per model |
| **Explainability** | Global SHAP importance, L1 coefficients, permutation importance, Gini importance, SHAP summary plot |
| **History** | All saved predictions, charts, per-row inputs, delete, clear, **CSV export** |
| **About & Method** | Objectives, methodology, technologies, limitations, references, developer |

## 4. System architecture

```
 data/raw/*.xlsx (Zenodo)                         Browser (HTML, Bootstrap 5, Chart.js)
        │                                                   │  fetch() JSON
        ▼                                                   ▼
 train.py ──► src/data_loader.py (load, validate, clean)    app.py (Flask)
        │     src/preprocessing.py (split, clip, pipeline)    ├─ pages (Jinja templates)
        │     src/feature_engineering.py                       ├─ /api/predict ──► src/predictor.py
        │     src/models.py (2 pipelines, GridSearchCV)        │                     ├─ joblib pipelines (models/)
        │     src/evaluation.py (CV, nested CV, curves)        │                     └─ SHAP explainers
        │     src/explainability.py (SHAP)                     ├─ /api/history ──► src/database.py ──► database/predictions.db
        ▼                                                      └─ /figures, /api/metrics, /api/dataset/*
 models/*.joblib, models/metadata.json,
 reports/metrics.json, reports/data_summary.json, reports/figures/*.png
```

The saved `.joblib` file for each model is a **complete pipeline** (feature engineering → imputation → outlier clipping → scaling → model), so the website applies exactly the same transformations and feature schema as training.

## 5. Dataset

| | |
|---|---|
| **Name** | Dataset used for the analysis of the work titled: *Identifying flash flood-prone watersheds using geomorphological and radar-derived rainfall features: a case study in Antioquia, Colombia* |
| **Authors** | Laura Martinez, Nicolás Velásquez, Luis Fernando Carvajal |
| **Source** | Zenodo, DOI [10.5281/zenodo.22099657](https://doi.org/10.5281/zenodo.22099657), version 1, 2026-08-25 |
| **Licence** | [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) (free use with attribution) |
| **Paper** | Rodríguez Martinez et al., *Natural Hazards* (2026), [doi:10.1007/s11069-026-08396-z](https://doi.org/10.1007/s11069-026-08396-z) |
| **File used** | `Data_geo_rain_cobertura.xlsx`: 125 watersheds × 56 columns (ID, 54 predictors, label) |
| **Region** | Aburrá Valley and surroundings, Central Andes of Colombia; elevations ≈130–3,800 m |
| **Label** | `Clasif` = 1 *flashy* (watershed with documented flash flood events 2012–2022, 68 watersheds); 0 *non-flashy* (randomly selected watershed with no documented event, 57 watersheds) |

All predictors come from the same study, region and period, so no unrelated datasets are merged. See [docs/DATASET.md](docs/DATASET.md) for the full variable list, the 16 selected features and the exact cleaning steps.

## 6. Algorithms

| Model | Why | Tuned hyperparameters (GridSearchCV) | Best |
|---|---|---|---|
| Logistic Regression | Linear, probabilistic, interpretable coefficients; L1 penalty does embedded feature selection | `C` ∈ {0.01…10}, penalty L1 / L2 (14 combos) | `C=0.1`, L1 |
| Random Forest | Bagging ensemble of trees; captures non-linear effects and interactions; robust to outliers and scale | `n_estimators`, `max_depth`, `min_samples_leaf`, `max_features` (48 combos) | 500 trees, depth 3, leaf 5, `sqrt` |

Both use `class_weight="balanced"`. Explainability: SHAP (`TreeExplainer`, `LinearExplainer`), coefficients/odds ratios, permutation importance, Gini importance.

## 7. Results (actual output of `python train.py`)

| Metric | LR · repeated CV (train, 50 folds) | LR · nested CV | LR · test (25) | RF · repeated CV | RF · nested CV | RF · test (25) |
|---|---|---|---|---|---|---|
| Accuracy | 0.771 ± 0.085 | 0.732 ± 0.106 | 0.560 | 0.829 ± 0.075 | 0.792 ± 0.043 | 0.720 |
| Precision | 0.823 ± 0.085 | 0.766 ± 0.118 | 0.636 | 0.807 ± 0.075 | 0.779 ± 0.051 | 0.733 |
| Recall | 0.741 ± 0.134 | 0.726 ± 0.160 | 0.500 | 0.909 ± 0.092 | 0.869 ± 0.061 | 0.786 |
| F1 | 0.773 ± 0.092 | 0.739 ± 0.125 | 0.560 | 0.852 ± 0.066 | 0.819 ± 0.037 | 0.759 |
| ROC-AUC | 0.849 ± 0.081 | 0.798 ± 0.074 | 0.636 | 0.825 ± 0.086 | 0.803 ± 0.071 | 0.662 |

- **Selected model:** Logistic Regression, by the pre-defined rule "highest mean ROC-AUC in repeated 5-fold CV on the training split". The test set was not used for selection.
- **Most reliable estimate:** nested CV ROC-AUC ≈ 0.80 for both models.
- **Held-out test set:** only 25 watersheds; test ROC-AUC 95 % bootstrap intervals are wide (LR 0.39–0.86, RF 0.43–0.87). This split (fixed with `random_state=42` before training) turned out harder than average: across 100 random 80/20 splits the tuned models average test ROC-AUC 0.798 (LR) and 0.789 (RF), and our split ranks at the 4th and 8th percentile. Test scores are reported as they came out.
- **Main drivers:** main channel slope and Melton index (the only two features kept by L1 Logistic Regression); Melton index, channel slope, relief, basin slope and HAND for Random Forest (mean |SHAP|). This matches the factors named in the source paper.
- **Feature subset check (5×5 CV ROC-AUC):** all 54 variables LR 0.822 / RF 0.806; selected 16 variables LR 0.835 / RF 0.793.

Figures are in `reports/figures/`; all numbers are in `reports/metrics.json`; per-watershed test predictions are in `sample_outputs/test_set_predictions.csv`.

## 8. Installation

Requires **Python 3.11–3.13** (developed and tested on 3.13).

```bash
cd flash-flood-risk
python -m venv venv
# Windows:      venv\Scripts\activate
# macOS/Linux:  source venv/bin/activate
pip install -r requirements.txt
```

The saved models were produced with the exact versions in `requirements.txt`. If you use different library versions and loading fails, simply retrain (next step).

## 9. Train the models

```bash
python train.py
```

Takes about 5 minutes on a 4-core laptop (most of it is nested cross-validation). It rewrites `data/processed/`, `models/`, `reports/metrics.json`, `reports/data_summary.json` and `reports/figures/`. Results are reproducible (`random_state=42`).

## 10. Run the website

```bash
python app.py
```

Open <http://127.0.0.1:5000>. All CSS/JS libraries are bundled in `static/vendor/`, so the site works offline.

## 11. Run the tests

```bash
python -m pytest -q
```

74 tests cover dependency imports, data validation and cleaning, feature engineering and clipping, split reproducibility, model loading, reproduction of the saved test metrics, SHAP additivity, input validation, all API endpoints, history storage/export/deletion, and that every page renders with no broken internal links or assets.

Optional browser check and screenshots (needs Node.js and Playwright): start the app, then `node scripts/take_screenshots.js`. It fails loudly on JavaScript console errors and checks for horizontal overflow on a phone-sized screen.

Notebooks: `pip install -r requirements-dev.txt`, then open `notebooks/` in Jupyter (`python scripts/build_notebooks.py` rebuilds and re-executes them).

## 12. API

| Method | Endpoint | Description |
|---|---|---|
| GET | `/api/health` | Loads the models; returns `{"status": "ok"}` |
| GET | `/api/metadata` | Feature schema (names, units, ranges, limits), risk bands, model info, versions |
| GET | `/api/metrics` | Full evaluation results |
| GET | `/api/dataset/summary` | Data quality, statistics, correlations, PCA, preprocessing before/after |
| GET | `/api/dataset/rows` | The 125 cleaned rows (16 features + label) |
| POST | `/api/predict` | Predict. Body: JSON with the 16 features, optional `label` (name) and `save` (default `true`) |
| GET | `/api/history` | Saved predictions (newest first) |
| GET | `/api/history/stats` | Counts by risk level, agreement rate, mean probability |
| GET | `/api/history/export.csv` | Download history as CSV |
| DELETE | `/api/history/<id>` | Delete one prediction |
| DELETE | `/api/history` | Delete all predictions |

Example:

```bash
curl -X POST http://127.0.0.1:5000/api/predict -H "Content-Type: application/json" -d '{
  "basin_slope_pct": 41.6, "channel_slope_pct": 22.9, "elev_mean_m": 1369.6, "relief_m": 1317,
  "melton_index": 459.2, "area_km2": 8.22, "drainage_density": 2.87, "hand_p50": 72, "twi_p50": 4.39,
  "sand_pct": 31.5, "clay_pct": 29.6, "ksat_mm_h": 6.61, "rain_max_hourly_p95_mm": 22.4,
  "rain_max_convective_mm_h": 93.4, "hours_rain_gt20mm": 255, "rain_acc_30d_mm": 479.3 }'
```

Response (abridged; full examples in `sample_outputs/`):

```json
{ "risk_level": "Very High", "probability": 0.908, "predicted_label": "Flashy", "primary_model": "logistic_regression",
  "models_agree": true,
  "results": { "logistic_regression": { "probability": 0.908, "risk_level": "Very High",
                 "explanation": { "summary": "Main channel slope and Melton index pushed the predicted flash flood risk up.", "contributions": [...] } },
               "random_forest": { "probability": 0.845, "risk_level": "Very High", "explanation": {...} } },
  "history_id": 1 }
```

Invalid input returns HTTP 422 with a message per field, e.g. `{"error": "Some inputs are invalid.", "fields": {"relief_m": "Must be a number."}}`.

**Risk levels** are equal-width bands of the predicted probability of the flashy class: Low < 25 % ≤ Moderate < 50 % ≤ High < 75 % ≤ Very High.

## 13. Sample predictions (real test watersheds)

| Watershed (test set) | Actual | LR P(flashy) | RF P(flashy) | Risk (selected model) |
|---|---|---|---|---|
| 10 | Flashy | 0.908 | 0.845 | Very High |
| 01 | Flashy | 0.873 | 0.742 | Very High |
| Amalfi5 | Non-flashy | 0.248 | 0.123 | Low |
| Aleat_narino1 | Non-flashy | 0.776 | 0.785 | Very High (a miss) |

All 25 are in `sample_outputs/test_set_predictions.csv`.

## 14. Project structure

```
flash-flood-risk/
├── app.py                  Flask app (pages + JSON API)
├── train.py                Reproducible training / evaluation script
├── config.py               Paths, feature schema, constants
├── requirements.txt        Pinned dependencies (requirements-dev.txt for notebooks)
├── data/raw/               Original Zenodo files (unchanged)
├── data/processed/         Cleaned data, train and test splits
├── src/                    data_loader, preprocessing, feature_engineering, models,
│                           evaluation, explainability, predictor, database
├── models/                 Saved pipelines (.joblib) + metadata.json
├── reports/                metrics.json, data_summary.json, figures/
├── templates/, static/     Website (Jinja, CSS, JS, bundled Bootstrap/Chart.js)
├── database/               SQLite file (created on first run)
├── notebooks/              01_data_exploration, 02_model_training_and_evaluation
├── tests/                  pytest suite
├── docs/                   DATASET.md, VIVA_GUIDE.md, research_paper_draft.md
├── screenshots/            Screenshots of every page
├── sample_outputs/         Example API responses, test-set predictions
└── scripts/                Screenshot and notebook builders
```

## 15. Limitations

- **Small sample:** 125 watersheds; test set of 25 gives wide confidence intervals.
- **One region:** Colombian Andes only. Retrain on local data before using elsewhere (Himalaya, Western Ghats, North-East India).
- **Susceptibility, not forecasting:** predicts whether a watershed is flash flood-prone, not whether a flood will happen on a given day. Rainfall inputs are long-term radar statistics.
- **Label noise:** non-flashy watersheds had *no documented* event; some may have had unreported floods.
- **Risk bands** are equal-width probability bands for communication; calibration was checked with limited data.
- **Feature choice** was made by hydrological reasoning after looking at the whole dataset, which may bias estimates slightly upward.
- **No regression task:** the dataset has no measured discharge or runoff, so no regression target was invented.

## 16. Future scope

- Add watersheds from Indian hilly regions (e.g. Uttarakhand, Himachal Pradesh) using SRTM DEM, IMD/GPM rainfall and event inventories.
- Spatial cross-validation (hold out whole sub-regions) to test geographic transfer.
- Event-level forecasting with real-time rainfall (GPM IMERG) once event-level labels exist.
- Probability calibration (Platt / isotonic) with more data; map-based interface.

## 17. References

1. Martinez, L., Velásquez, N., Carvajal, L. F. (2026). Dataset … Antioquia, Colombia. Zenodo. https://doi.org/10.5281/zenodo.22099657
2. Rodríguez Martinez, L., Velásquez, N., Carvajal-Serna, L. F., Coy Pertuz, M. M. (2026). Identifying flash flood-prone watersheds using geomorphological and radar-derived rainfall features: a case study in Antioquia, Colombia. *Natural Hazards*. https://doi.org/10.1007/s11069-026-08396-z
3. Breiman, L. (2001). Random forests. *Machine Learning*, 45(1), 5–32.
4. Tibshirani, R. (1996). Regression shrinkage and selection via the lasso. *JRSS B*, 58(1), 267–288.
5. Hosmer, D. W., Lemeshow, S., Sturdivant, R. X. (2013). *Applied Logistic Regression* (3rd ed.). Wiley.
6. Lundberg, S. M., Lee, S.-I. (2017). A unified approach to interpreting model predictions. *NeurIPS 30*.
7. Lundberg, S. M., et al. (2020). From local explanations to global understanding with explainable AI for trees. *Nature Machine Intelligence*, 2, 56–67.
8. Pedregosa, F., et al. (2011). Scikit-learn: Machine learning in Python. *JMLR*, 12, 2825–2830.
9. Cawley, G. C., Talbot, N. L. C. (2010). On over-fitting in model selection and subsequent selection bias in performance evaluation. *JMLR*, 11, 2079–2107.
10. Melton, M. A. (1965). The geomorphic and paleoclimatic significance of alluvial deposits in southern Arizona. *Journal of Geology*, 73(1), 1–38.
11. Rennó, C. D., et al. (2008). HAND, a new terrain descriptor using SRTM-DEM. *Remote Sensing of Environment*, 112(9), 3469–3481.
12. Beven, K. J., Kirkby, M. J. (1979). A physically based, variable contributing area model of basin hydrology. *Hydrological Sciences Bulletin*, 24(1), 43–69.

## 18. Developer

Cherry · B.Tech, Artificial Intelligence and Machine Learning (Third Year) · Supervised Machine Learning course project.

Data © the dataset authors, CC BY 4.0. Bootstrap (MIT), Bootstrap Icons (MIT) and Chart.js (MIT) are bundled under their licences in `static/vendor/`.
