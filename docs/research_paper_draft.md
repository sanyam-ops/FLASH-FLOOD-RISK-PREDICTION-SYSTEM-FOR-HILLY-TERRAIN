# Machine Learning-Based Flash Flood Risk Assessment for Hilly Terrain Using Environmental and Geospatial Parameters

*Draft technical report, ready to be re-formatted into the required paper template. All numbers come from `reports/metrics.json` produced by `python train.py` (random_state = 42). Author/affiliation block to be filled in according to the template.*

**Author:** Cherry, B.Tech (Artificial Intelligence and Machine Learning), Third Year

---

## Abstract

Flash floods in mountainous watersheds develop within hours of intense rainfall and leave little time for warning. Identifying which watersheds are prone to them supports land-use planning and early-warning prioritisation. This work builds and evaluates a supervised machine learning pipeline for flash flood proneness using a real, openly licensed dataset of 125 watersheds in the Aburrá Valley region of the Colombian Andes, each described by geomorphological, soil and radar-derived rainfall variables and labelled as flashy (documented flash flood events, 2012–2022; n = 68) or non-flashy (randomly selected, no documented event; n = 57). Sixteen physically motivated features were selected, two engineered features were added, and a leak-free preprocessing pipeline (median imputation, percentile clipping, standardisation) was combined with two classifiers: L1/L2-regularised Logistic Regression and Random Forest. Hyperparameters were tuned by grid search with repeated stratified cross-validation. In nested cross-validation the two models reached ROC-AUC 0.798 ± 0.074 (Logistic Regression) and 0.803 ± 0.071 (Random Forest), with F1-scores of 0.739 and 0.819. On a fixed 25-watershed hold-out set, ROC-AUC was 0.636 and 0.662 with wide bootstrap intervals; a split-sensitivity analysis showed that this split ranks at the 4th–8th percentile of 100 random splits. SHAP analysis and the sparse L1 solution consistently identify main channel slope, the Melton ruggedness index, relief and basin slope as the dominant drivers, in agreement with the source study. The models are deployed in a Flask web application that returns a probability, a four-level risk band and a per-prediction SHAP explanation. The system is an educational decision-support prototype and is not validated for operational warning.

**Keywords:** flash flood susceptibility; hilly terrain; logistic regression; random forest; nested cross-validation; SHAP; explainable AI; geomorphometry

---

## 1. Introduction

Flash floods are floods that rise within minutes to a few hours of heavy rainfall. Mountain regions are especially exposed because steep slopes, high relief and short concentration times convert intense rain into fast runoff. In India, disasters such as the 2013 Kedarnath floods in Uttarakhand and the 2023 monsoon floods in Himachal Pradesh show how destructive these events are in hilly terrain.

Forecasting individual flash floods requires real-time rainfall and hydrological modelling. A complementary and cheaper question is *susceptibility*: which watersheds, because of their terrain, soils and rainfall climate, tend to produce flash floods? Answering it helps prioritise monitoring, warning infrastructure and land-use controls.

Supervised machine learning can learn this relationship from watersheds whose flood history is known. This report presents an end-to-end, reproducible implementation using real labelled data, two interpretable classifiers, rigorous evaluation and explainability, deployed as a web application.

## 2. Literature review

*(To be expanded with sources the author has read in full; every reference must be checked against the publisher page before submission.)*

- **Flash flood databases and severity.** Gourley et al. (2013) compiled a unified flash flood database for the United States. Saharia et al. (2017) defined a "flashiness" variable from long-term gauge records and related flood severity to geomorphological and climatological variables, mapping flash flood severity across the conterminous US.
- **Machine learning for flood susceptibility.** Studies such as Tehrany et al. (2014) and Khosravi et al. (2018) applied support vector machines, decision-tree ensembles and statistical models to flood/flash-flood inventories with terrain, hydrology and land-cover conditioning factors, generally reporting that tree ensembles perform well and that slope, elevation and drainage-related factors are influential.
- **Source study for this work.** Rodríguez Martinez et al. (2026) analysed watersheds in Antioquia, Colombia, combining geomorphological indices (slope, relief, Melton index, HAND) with radar-derived rainfall features, and found that these terrain and rainfall-intensity characteristics discriminate flashy from non-flashy watersheds. Their dataset is the one used here.
- **Methods.** Random forests (Breiman, 2001) and L1-regularised logistic regression (Tibshirani, 1996) are standard tabular classifiers. Nested cross-validation avoids optimistic bias from hyperparameter selection (Cawley & Talbot, 2010). SHAP values (Lundberg & Lee, 2017; Lundberg et al., 2020) provide additive, consistent per-prediction explanations.

**Gap addressed.** Many student and applied projects use synthetic or undocumented "flood prediction" tables. This work uses a documented, peer-reviewed, openly licensed labelled dataset from hilly terrain, reports nested and split-sensitivity estimates rather than a single optimistic score, and makes every prediction explainable in a deployed tool.

## 3. Problem statement

Given 16 terrain, drainage, soil and rainfall characteristics of a mountain watershed, estimate the probability that it is flash flood-prone (binary label from documented events), map the probability to a risk level, and explain the factors behind each estimate.

## 4. Objectives

1. Use real, documented, licensed labelled data from hilly terrain.
2. Build a leakage-free preprocessing pipeline.
3. Train, tune and compare Logistic Regression and Random Forest.
4. Evaluate with repeated CV, nested CV and a held-out test set, and quantify split sensitivity.
5. Explain predictions globally and locally.
6. Deploy the trained pipelines in a web application with prediction history.

## 5. Dataset description

- **Source:** Martinez, Velásquez & Carvajal (2026), Zenodo, doi:10.5281/zenodo.22099657, CC BY 4.0; supporting Rodríguez Martinez et al. (2026), *Natural Hazards*.
- **Study area:** Aburrá Valley and surroundings, Central Andes of Colombia; elevations ≈130–3,800 m; mean basin slopes 12.5–45 %.
- **Unit:** watershed. **Size:** 125 rows × 54 predictors.
- **Label:** 1 = flashy (documented flash flood events 2012–2022; 68), 0 = randomly selected watershed without documented event (57).
- **Predictor groups:** 22 geomorphological, 12 topographic-index percentiles (TWI, HAND, rDUNE), 5 soil, 15 radar-rainfall statistics.
- **Quality:** no missing values, no duplicates, no negative values.

**Table 1. Selected features (n = 16).**

| Group | Features |
|---|---|
| Terrain | basin slope (%), main channel slope (%), mean elevation (m), relief (m), Melton index |
| Drainage | area (km²), drainage density (km/km²), HAND median (m), TWI median |
| Soil | sand (%), clay (%), saturated hydraulic conductivity (mm/h) |
| Rainfall | P95 of daily maximum hourly rainfall (mm), maximum convective intensity (mm/h), hours > 20 mm/h, mean 30-day accumulation (mm) |

Features were selected by hydrological relevance and redundancy (e.g. 30-, 60- and 90-day accumulations correlate at r ≈ 1.00). Variables in the original project brief that the dataset does not contain (land use, temperature, distance to river, soil moisture) were not imputed or merged from other sources.

## 6. Proposed methodology

1. Load and validate the published file; translate column names; drop the ID column from model inputs.
2. Stratified 80/20 split (100 training / 25 test), fixed seed.
3. Pipeline per model: feature engineering → median imputation → 1st/99th-percentile clipping → (StandardScaler for LR) → classifier.
4. Grid search with 5-fold × 3-repeat stratified CV on the training split (ROC-AUC).
5. Evaluation: repeated 5-fold CV × 10 on the training split; nested CV (outer 5 × 2, inner 5) on all data; held-out test with 2,000-sample bootstrap CI; 100 random-split sensitivity analysis; out-of-fold calibration.
6. Model selection rule fixed in advance: highest mean repeated-CV ROC-AUC on the training split.
7. Explanation: SHAP (Tree and Linear explainers), coefficients, permutation importance (test set, 30 repeats), Gini importance.
8. Deployment: Flask application loading the serialised pipelines.

## 7. System architecture

Training (`train.py`) produces serialised pipelines (`models/*.joblib`), metadata (feature schema, ranges, risk bands, library versions), metrics and figures. The Flask application exposes HTML pages and a JSON API (`/api/predict`, `/api/history`, `/api/metrics`, `/api/dataset/*`). A prediction request is validated, passed through both pipelines and both SHAP explainers, stored in SQLite and returned as JSON; the browser renders the result with Chart.js. *(Insert architecture figure: see README section 4.)*

## 8. Data preprocessing

- **Feature engineering:** `log_area = ln(1 + area)` to reduce right skew (2–265 km²); `slope_x_rain = basin slope × P95 hourly rain / 100` to represent the interaction between steepness and rainfall intensity.
- **Imputation:** median, learned on training folds.
- **Outliers:** IQR screening found 0–13 outliers per feature, all physically plausible; they were retained and winsorised at the 1st/99th training percentiles.
- **Scaling:** StandardScaler for Logistic Regression; none for Random Forest.
- **Imbalance:** mild (1.19 : 1); handled with `class_weight = "balanced"` rather than synthetic oversampling.
- **Encoding:** not required (all inputs numeric, binary label).
- **Dimensionality reduction:** PCA used for visualisation only (PC1 32.4 %, PC2 19.6 % of variance); models use original features to preserve interpretability.
- **Leakage control:** all fitted steps inside the scikit-learn pipeline, re-fitted within every CV fold.

## 9. Classification models

**Logistic Regression.** p = σ(b₀ + Σ bᵢxᵢ), trained with balanced log-loss and an L1 or L2 penalty; grid C ∈ {0.01, 0.03, 0.1, 0.3, 1, 3, 10} × {L1, L2} (liblinear solver). Best: C = 0.1, L1 (CV ROC-AUC 0.837).

**Random Forest.** Bagged ensemble of CART trees with random feature subsets; grid n_estimators ∈ {200, 500}, max_depth ∈ {3, 5, 8, None}, min_samples_leaf ∈ {1, 3, 5}, max_features ∈ {√p, 0.5p}. Best: 500 trees, depth 3, min leaf 5, √p (CV ROC-AUC 0.825).

## 10. Ensemble learning

Random Forest is the ensemble component: bootstrap aggregation of 500 decorrelated trees reduces variance relative to a single tree. The selected shallow configuration (depth 3, leaf ≥ 5) reflects the small sample, where strong regularisation outperformed deeper trees in cross-validation.

## 11. Explainable AI

- **Sparse coefficients.** L1 retained only main channel slope (β = 0.551, odds ratio 1.73 per s.d.) and Melton index (β = 0.423, OR 1.53).
- **SHAP (Random Forest), mean |SHAP| on training data:** Melton index 0.092, main channel slope 0.081, relief 0.042, basin slope 0.040, HAND 0.025, log area 0.024; rainfall variables ≤ 0.012.
- **Local explanations:** for a test watershed with documented flash floods (ID 10), the models predicted 0.908 (LR) and 0.845 (RF); SHAP attributes the risk mainly to its high Melton index (459) and channel slope (22.9 %).
- **Additivity check:** base value + Σ SHAP reproduces the model output to < 10⁻⁶ (automated test).

*(Insert Figure: `reports/figures/shap_summary_random_forest.png`.)*

## 12. Regression analysis

No regression model was trained. The dataset provides no measured continuous flood quantity (discharge, depth or runoff volume), and deriving one from the predictors would create a circular, fabricated target. A regression task is listed as future work, conditional on gauge data (e.g. peak discharge for each watershed).

## 13. Experimental results

**Table 2. Classification performance (mean ± s.d.).**

| Metric | LR repeated CV (train, 50 folds) | LR nested CV (10 folds) | LR test (n = 25) | RF repeated CV | RF nested CV | RF test |
|---|---|---|---|---|---|---|
| Accuracy | 0.771 ± 0.085 | 0.732 ± 0.106 | 0.560 | 0.829 ± 0.075 | 0.792 ± 0.043 | 0.720 |
| Precision | 0.823 ± 0.085 | 0.766 ± 0.118 | 0.636 | 0.807 ± 0.075 | 0.779 ± 0.051 | 0.733 |
| Recall | 0.741 ± 0.134 | 0.726 ± 0.160 | 0.500 | 0.909 ± 0.092 | 0.869 ± 0.061 | 0.786 |
| F1 | 0.773 ± 0.092 | 0.739 ± 0.125 | 0.560 | 0.852 ± 0.066 | 0.819 ± 0.037 | 0.759 |
| ROC-AUC | 0.849 ± 0.081 | 0.798 ± 0.074 | 0.636 | 0.825 ± 0.086 | 0.803 ± 0.071 | 0.662 |
| Average precision | 0.850 | – | 0.700 | 0.818 | – | 0.679 |
| Brier score | 0.175 (OOF) | – | 0.238 | 0.158 (OOF) | – | 0.230 |

**Test confusion matrices [[TN, FP], [FN, TP]]:** LR [[7, 4], [7, 7]]; RF [[7, 4], [3, 11]].
**Test ROC-AUC 95 % bootstrap CI:** LR 0.39–0.86; RF 0.43–0.87.
**Split sensitivity (100 random stratified 80/20 splits, tuned hyperparameters):** test ROC-AUC LR 0.798 ± 0.088 (5th–95th percentile 0.66–0.94), RF 0.789 ± 0.081 (0.65–0.91); the fixed split ranks at the 4th (LR) and 8th (RF) percentile.
**Feature subset check (5 × 5 CV ROC-AUC):** all 54 features LR 0.822 / RF 0.806; selected 16 LR 0.835 / RF 0.793.
**Selected model:** Logistic Regression (by the pre-registered training-CV rule).

*(Insert Figures: `cv_comparison.png`, `roc_pr_curves.png`, `confusion_matrices.png`, `calibration_curve.png`, `correlation_heatmap.png`, `feature_distributions.png`.)*

## 14. Discussion

Both models discriminate flashy from non-flashy watersheds well above chance, with nested-CV ROC-AUC ≈ 0.80. The difference between models is within one standard deviation; Random Forest offers higher recall and F1 (fewer missed flashy watersheds), whereas Logistic Regression offers a two-variable, fully transparent rule. The gap between training-split CV (0.85 / 0.83) and nested CV (0.80) quantifies optimistic bias from tuning on 100 samples, and the low fixed-split test scores illustrate the variance of a 25-sample hold-out set; the split-sensitivity analysis places that split in the lower tail. Reporting all three estimates gives a more honest picture than any single number.

The explanations are physically coherent: steeper channels and more rugged, high-relief basins concentrate runoff quickly, while larger basins and higher wetness indices attenuate the response. Rainfall statistics contribute little, plausibly because all watersheds share one regional radar climatology, which limits between-watershed contrast. These drivers match those reported by the source study.

## 15. Limitations

1. Small sample (125) and small test set (25).
2. Single region (Colombian Andes); transfer to other mountain ranges is untested.
3. Susceptibility labels, not event forecasts; rainfall inputs are climatological statistics.
4. Possible label noise in randomly selected non-flashy watersheds.
5. Equal-width risk bands are a communication device; calibration was assessed on limited data.
6. Feature subset chosen after exploratory analysis of the full dataset (possible mild optimistic bias).
7. No regression target available.

## 16. Conclusion

Using a real, documented dataset from hilly terrain, a carefully validated pipeline with two classical supervised models identifies flash flood-prone watersheds with a nested-CV ROC-AUC of about 0.80 and attributes the risk mainly to channel slope, ruggedness and relief. The deployed web application makes these predictions and their explanations accessible, while clearly stating that it is an educational decision-support prototype.

## 17. Future scope

- Assemble a comparable labelled dataset for Indian Himalayan and Western Ghats watersheds (SRTM DEM, GPM IMERG / IMD rainfall, event inventories) and test geographic transfer with spatial cross-validation.
- Event-level prediction with real-time rainfall once event-level labels exist.
- Regression of peak discharge or flashiness where gauge data exist.
- Probability recalibration (Platt or isotonic) with more data; map-based interface.

## 18. References

1. Martinez, L., Velásquez, N., Carvajal, L. F. (2026). Dataset used for the analysis of the work titled: Identifying flash flood-prone watersheds using geomorphological and radar-derived rainfall features: a case study in Antioquia, Colombia (Version 1) [Data set]. Zenodo. https://doi.org/10.5281/zenodo.22099657
2. Rodríguez Martinez, L., Velásquez, N., Carvajal-Serna, L. F., Coy Pertuz, M. M. (2026). Identifying flash flood-prone watersheds using geomorphological and radar-derived rainfall features: a case study in Antioquia, Colombia. *Natural Hazards*. https://doi.org/10.1007/s11069-026-08396-z
3. Saharia, M., Kirstetter, P.-E., Vergara, H., Gourley, J. J., Hong, Y., Giroud, M. (2017). Mapping flash flood severity in the United States. *Journal of Hydrometeorology*, 18(2), 397–411. https://doi.org/10.1175/JHM-D-16-0082.1
4. Gourley, J. J., et al. (2013). A unified flash flood database across the United States. *Bulletin of the American Meteorological Society*, 94(6), 799–805.
5. Tehrany, M. S., Pradhan, B., Jebur, M. N. (2014). Flood susceptibility mapping using a novel ensemble weights-of-evidence and support vector machine models in GIS. *Journal of Hydrology*, 512, 332–343.
6. Khosravi, K., Pham, B. T., Chapi, K., et al. (2018). A comparative assessment of decision trees algorithms for flash flood susceptibility modeling at Haraz watershed, northern Iran. *Science of the Total Environment*, 627, 744–755.
7. Breiman, L. (2001). Random forests. *Machine Learning*, 45(1), 5–32.
8. Tibshirani, R. (1996). Regression shrinkage and selection via the lasso. *Journal of the Royal Statistical Society: Series B*, 58(1), 267–288.
9. Hosmer, D. W., Lemeshow, S., Sturdivant, R. X. (2013). *Applied Logistic Regression* (3rd ed.). Wiley.
10. Cawley, G. C., Talbot, N. L. C. (2010). On over-fitting in model selection and subsequent selection bias in performance evaluation. *Journal of Machine Learning Research*, 11, 2079–2107.
11. Lundberg, S. M., Lee, S.-I. (2017). A unified approach to interpreting model predictions. *Advances in Neural Information Processing Systems*, 30.
12. Lundberg, S. M., Erion, G., Chen, H., et al. (2020). From local explanations to global understanding with explainable AI for trees. *Nature Machine Intelligence*, 2, 56–67.
13. Pedregosa, F., et al. (2011). Scikit-learn: Machine learning in Python. *Journal of Machine Learning Research*, 12, 2825–2830.
14. Melton, M. A. (1965). The geomorphic and paleoclimatic significance of alluvial deposits in southern Arizona. *Journal of Geology*, 73(1), 1–38.
15. Rennó, C. D., Nobre, A. D., Cuartas, L. A., et al. (2008). HAND, a new terrain descriptor using SRTM-DEM: Mapping terra-firme rainforest environments in Amazonia. *Remote Sensing of Environment*, 112(9), 3469–3481.
16. Beven, K. J., Kirkby, M. J. (1979). A physically based, variable contributing area model of basin hydrology. *Hydrological Sciences Bulletin*, 24(1), 43–69.

*Note for final submission: references 1 and 2 and the DOI of reference 3 were confirmed from their online records during this project. All other details (author lists, volumes, pages), especially references 3–6, 12 and 15, are cited from general knowledge of the literature: open each one and confirm before submitting.*

---

### Appendix: figure and table list for formatting

| Item | File |
|---|---|
| Fig. 1 System architecture | README section 4 (redraw in template style) |
| Fig. 2 Feature distributions by class | `reports/figures/feature_distributions.png` |
| Fig. 3 Correlation heatmap | `reports/figures/correlation_heatmap.png` |
| Fig. 4 CV metric comparison | `reports/figures/cv_comparison.png` |
| Fig. 5 ROC and PR curves | `reports/figures/roc_pr_curves.png` |
| Fig. 6 Confusion matrices | `reports/figures/confusion_matrices.png` |
| Fig. 7 Calibration | `reports/figures/calibration_curve.png` |
| Fig. 8 SHAP summary | `reports/figures/shap_summary_random_forest.png` |
| Fig. 9 Web application | `screenshots/06_predict_result.png` |
| Table 1 Features | Section 5 |
| Table 2 Results | Section 13 |
