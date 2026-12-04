# Viva and presentation guide

This guide explains the whole project in simple language so you can present it and answer teachers' questions confidently. Every number here comes from the actual run of `train.py` (see `reports/metrics.json`).

---

## Part A. The project in one minute

> "Flash floods are sudden floods that come within a few hours of heavy rain, mostly in hilly areas. Our project predicts whether a mountain watershed is **flash flood-prone**. We used a **real, published, labelled dataset** of 125 watersheds from the Andes mountains in Colombia, released on Zenodo under a CC BY 4.0 licence by researchers from Universidad Nacional de Colombia. Each watershed has terrain, drainage, soil and radar-rainfall features, and a label saying whether flash floods were actually recorded there between 2012 and 2022.
>
> We trained and compared **two supervised classification models**: **Logistic Regression** and **Random Forest**. Both are inside scikit-learn pipelines with imputation, outlier clipping, feature engineering and scaling, tuned with GridSearchCV, and evaluated with cross-validation, nested cross-validation and a held-out test set. Both reach a ROC-AUC of about **0.80** in nested cross-validation. We explain every prediction with **SHAP**. The steepness of the main channel and the Melton ruggedness index turned out to be the strongest drivers, which matches the original research paper.
>
> Everything runs in a **Flask website** with eight sections: dashboard, dataset, preprocessing, models, prediction, explainability, history (SQLite, CSV export) and about."

---

## Part B. Suggested presentation flow (8–10 minutes)

1. **Problem (1 min):** what a flash flood is; why hilly terrain is risky; examples (Kedarnath 2013, Himachal 2023) to connect with India; our goal.
2. **Data (1.5 min):** open the *Dataset* page. Source, licence, what a row is, what the label means, 125 rows, 68 vs 57. Show the class balance and the distribution of *Main channel slope* by class (orange bars shift right: flashy watersheds are steeper).
3. **Preprocessing (1 min):** *Preprocessing* page. The 8 pipeline steps; no leakage; before/after charts.
4. **Models (2 min):** *Models & Evaluation* page. What LR and RF are; the tuning grids; metrics table; confusion matrix; ROC curve. Explain why nested CV is the main number.
5. **Live demo (2 min):** *Predict Risk*. Click "Test watershed (actually flashy)" → Predict → Very High, 90.8 %. Read the SHAP sentence. Then load the non-flashy example → Low. Then change *Main channel slope* from 22.9 to 3 and show the risk drop.
6. **Explainability (1 min):** *Explainability* page: SHAP importance, L1 coefficients.
7. **History & close (1 min):** *History* page, CSV export. Limitations and future scope (Indian data).

---

## Part C. The dataset: questions and answers

**Q1. Which dataset did you use?**
"Dataset used for the analysis of the work titled: Identifying flash flood-prone watersheds using geomorphological and radar-derived rainfall features: a case study in Antioquia, Colombia" by Martinez, Velásquez and Carvajal, on Zenodo, DOI 10.5281/zenodo.22099657, licence CC BY 4.0. It supports a 2026 paper in the journal *Natural Hazards* (DOI 10.1007/s11069-026-08396-z).

**Q2. Is it real data or synthetic?**
Real. The features were measured from elevation models, soil maps and a weather radar, and the labels are based on flash flood events actually recorded between 2012 and 2022. We did not generate or modify any values; we only translated column names from Spanish.

**Q3. Why not an Indian dataset?**
We searched for an openly licensed, *labelled* flash-flood dataset for Indian hilly regions with documented features and did not find one we could legally download and use. Most Indian studies publish maps, not the labelled table. The Colombian Andes are steep, tropical and monsoon-like in rainfall intensity, so the physics is similar. Applying this to India would need retraining on Indian data; that is our future scope.

**Q4. What is one row?**
One watershed (catchment): the area of land that drains to one outlet point on a stream.

**Q5. What exactly is the label?**
`Clasif = 1` (flashy) if the watershed had documented flash flood events in 2012–2022, `0` (non-flashy) if it was randomly selected and had no documented event. So the model learns *susceptibility*: which kind of watershed tends to have flash floods.

**Q6. How many samples and features?**
125 rows, 54 predictors. We used 16. Classes: 68 flashy, 57 non-flashy.

**Q7. Why only 16 of 54 features?**
(a) Many are near-duplicates: 30/60/90-day rainfall sums correlate at about 1.0; TWI percentiles correlate at 0.94–0.96. (b) With 125 rows, fewer features reduce overfitting. (c) A user must type every feature into the prediction form. (d) We checked: 16 features give about the same ROC-AUC as all 54 (LR 0.835 vs 0.822; RF 0.793 vs 0.806).

**Q8. The brief mentions land use, temperature, distance from river and soil moisture. Where are they?**
They are not in this dataset, and we did not invent them. HAND (height above nearest drainage) is the closest proxy for distance from river. Merging unrelated datasets from other places or years would be scientifically wrong.

**Q9. Was there missing data, duplicates or outliers?**
No missing values and no duplicates. There are real extreme values (e.g. 13 watersheds are IQR outliers in "hours with rain > 20 mm/h"). They are real mountains, not errors, so we kept them and only clipped them at the 1st/99th percentile, learned on the training data.

**Q10. Is the dataset balanced?**
Mildly imbalanced: 68 vs 57 (ratio 1.19). We used `class_weight="balanced"`.

---

## Part D. Theory you must know

### D1. Supervised learning
Learning a function from inputs X to a known output y using labelled examples. **Classification** predicts a category (here flashy / non-flashy); **regression** predicts a number. Our task is binary classification. We did not do regression because the dataset has no measured continuous target (like discharge); inventing one would be fabricating data.

### D2. Logistic Regression
- Computes a linear score `z = b₀ + b₁x₁ + … + bₙxₙ` and passes it through the **sigmoid** `p = 1 / (1 + e^(−z))` to get a probability between 0 and 1.
- `z` is the **log-odds**: `log(p / (1 − p))`. A coefficient `b` means: one unit increase of that feature changes the log-odds by `b`, i.e. multiplies the odds by `e^b`.
- Trained by minimising **log loss** (binary cross-entropy): `−[y log p + (1 − y) log(1 − p)]`.
- **Regularisation** adds a penalty to stop overfitting. **L2 (ridge)** adds `Σb²`, shrinking all coefficients. **L1 (lasso)** adds `Σ|b|`, which can make coefficients exactly 0, so it also selects features. `C` is the *inverse* of regularisation strength: small C = strong penalty.
- **Our result:** best `C = 0.1` with **L1**. It kept only 2 of 17 features: **main channel slope** (coef 0.551, odds ratio 1.73) and **Melton index** (coef 0.423, odds ratio 1.53). Interpretation: one standard deviation steeper channel multiplies the odds of being flashy by 1.73.
- Needs **scaled** features because the penalty treats all coefficients equally.

### D3. Decision tree (building block of Random Forest)
Splits the data with questions like "Melton index ≤ 150?". At each node it chooses the split that reduces **Gini impurity** the most: `Gini = 1 − Σ pₖ²` (0 = pure node). Trees handle non-linear effects and interactions, need no scaling, but a single deep tree overfits.

### D4. Random Forest
- **Bagging** (bootstrap aggregating): train many trees, each on a random sample *with replacement* of the training rows.
- **Feature randomness:** at each split a tree only considers a random subset of features (`max_features="sqrt"` → √17 ≈ 4). This makes trees different from each other.
- Final probability = average of all trees' probabilities. Averaging many de-correlated trees reduces **variance** (overfitting).
- **Our result:** 500 trees, `max_depth = 3`, `min_samples_leaf = 5`, `max_features = "sqrt"`. Shallow trees were best, which makes sense for only 100 training rows.

### D5. Why these two models?
They are complementary. **Logistic Regression** is simple, linear, fast and fully interpretable (coefficients). **Random Forest** is a non-linear ensemble that captures interactions and is robust to outliers. Comparing a strong interpretable baseline with a flexible ensemble is standard practice. With only 125 rows, more complex models (deep nets, boosting with many trees) would mostly overfit.

### D6. Preprocessing steps and why
| Step | What | Why |
|---|---|---|
| Validation | schema, labels, numeric types, negatives | catch corrupted input early |
| Feature engineering | `log_area = log(1 + area)`; `slope_x_rain = slope × P95 rain / 100` | area is right-skewed (2–265 km²); steep slope matters most when intense rain falls on it |
| Median imputation | fill missing with training median | robust to outliers; needed for future inputs even though our data has none |
| Outlier clipping (winsorising) | clip at 1st/99th percentile of training data | limits influence of extremes on LR without deleting real watersheds |
| StandardScaler | `(x − mean) / std` | puts features on one scale for LR's penalty; trees do not need it |
| MinMaxScaler | `(x − min) / (max − min)` → [0, 1] | shown for comparison; sensitive to extremes, so StandardScaler was used |
| Encoding | not needed | all 16 inputs are numeric; the label is already 0/1. The only text column (ID) is dropped |

**Data leakage** = information from the test data influencing training. We avoid it because every learned step (imputer median, clip bounds, scaler mean/std) is inside one scikit-learn `Pipeline`. In cross-validation the pipeline is re-fitted on each training fold only.

### D7. Class imbalance and SMOTE
SMOTE creates synthetic minority-class points by interpolating between neighbours. We did **not** use it: our imbalance is mild (1.19 : 1), and with only 100 training rows synthetic points add little and can blur the real class boundary. Instead `class_weight="balanced"` gives each class weight `n_samples / (2 × n_class)` in the loss.

### D8. Splitting and cross-validation
- **Stratified 80/20 split:** 100 training, 25 test watersheds, same class ratio in both. `random_state = 42` (fixed before training).
- **k-fold CV:** split training data into 5 parts; train on 4, validate on 1; repeat 5 times. **Repeated** CV repeats this 10 times with different shuffles → 50 scores → mean ± std.
- **Nested CV:** an *outer* CV loop for testing and an *inner* CV loop (GridSearchCV) for tuning, so tuning never sees the outer test fold. This gives an unbiased estimate of the whole procedure. We used 5 outer folds × 2 repeats.
- **Why three kinds of numbers?** Repeated CV on the training split chooses the model. Nested CV is the honest overall estimate. The held-out test set is a final check, but with 25 rows it is noisy.

### D9. Hyperparameter tuning
- **GridSearchCV** tries every combination in a grid (LR: 7 values of C × 2 penalties = 14; RF: 2 × 4 × 3 × 2 = 48) with 5-fold × 3-repeat CV and picks the best mean ROC-AUC.
- RandomizedSearchCV (samples random combinations) and Bayesian optimisation (models the score surface to choose the next trial) help when grids are huge. Our grids are small, so exhaustive grid search is affordable and exact.

### D10. Evaluation metrics
Confusion matrix terms (positive = flashy): **TP** flashy predicted flashy; **TN** non-flashy predicted non-flashy; **FP** false alarm; **FN** missed flashy watershed.
- **Accuracy** = (TP + TN) / all.
- **Precision** = TP / (TP + FP): of the watersheds we flagged, how many really are flashy.
- **Recall (sensitivity)** = TP / (TP + FN): of the truly flashy ones, how many we caught. For hazards, recall matters a lot (a missed flashy watershed is costly).
- **F1** = harmonic mean of precision and recall.
- **ROC curve** plots TPR (recall) vs FPR = FP / (FP + TN) at every threshold. **ROC-AUC** = probability that a random flashy watershed gets a higher score than a random non-flashy one. 0.5 = random, 1.0 = perfect.
- **Precision–recall curve / average precision**: focuses on the positive class.
- **Brier score** = mean (p − y)²: accuracy of the probabilities (lower is better).
- **Calibration curve**: predicted probability vs observed fraction. Close to the diagonal = trustworthy probabilities.
- **Why ROC-AUC for model selection, not accuracy?** Accuracy depends on one threshold (0.5) and on class balance; ROC-AUC measures ranking quality across all thresholds.

### D11. Explainable AI
- **SHAP** (SHapley Additive exPlanations) uses Shapley values from cooperative game theory: each feature is a "player", and its SHAP value is its average marginal contribution to the prediction over all possible orders of adding features. Key property: `base value + Σ SHAP = model output` (our tests verify this). Tree SHAP is exact and fast for tree models; for linear models SHAP = `coef × (x − mean)`.
- **Global importance** = mean |SHAP| over many rows. **Local explanation** = SHAP values for one prediction (shown on the Predict page with a sentence generated from those values).
- **Permutation importance:** shuffle one feature in the test set and measure how much ROC-AUC drops.
- **Gini importance:** total impurity decrease from splits on that feature in the forest (can favour high-cardinality features, hence we also show SHAP).
- **LIME** (not used) fits a small linear model around one prediction using perturbed samples. We chose SHAP because it has exact algorithms for both of our models and its values add up exactly to the prediction.

### D12. PCA
Principal Component Analysis rotates standardised features into uncorrelated directions ordered by variance. PC1 and PC2 explain 32.4 % and 19.6 %. We use PCA only to **visualise** the data (Dataset page). We did not feed PCA components to the models because 16 features is already small and PCA would destroy interpretability.

---

## Part E. Results: what to say

| | Logistic Regression | Random Forest |
|---|---|---|
| ROC-AUC, repeated CV (train) | 0.849 ± 0.081 | 0.825 ± 0.086 |
| **ROC-AUC, nested CV** | **0.798 ± 0.074** | **0.803 ± 0.071** |
| F1, nested CV | 0.739 | 0.819 |
| Test accuracy / F1 / ROC-AUC (25 rows) | 0.560 / 0.560 / 0.636 | 0.720 / 0.759 / 0.662 |
| Test confusion matrix [[TN, FP], [FN, TP]] | [[7, 4], [7, 7]] | [[7, 4], [3, 11]] |

**Q. Which model is best?**
By our pre-defined rule (highest repeated-CV ROC-AUC on the training split) Logistic Regression was selected. In nested CV the two are practically tied (0.798 vs 0.803). Random Forest has higher recall and F1, and did better on the small test set. The website shows **both** predictions so the user can see agreement or disagreement. Picking a model by looking at the test set would be cheating, so we did not change the rule afterwards.

**Q. Why is the test score lower than CV?**
The test set has only 25 watersheds, so one wrong watershed changes accuracy by 4 percentage points. The 95 % bootstrap interval for test ROC-AUC is very wide (LR 0.39–0.86, RF 0.43–0.87). `train.py` also re-scores each tuned model on 100 random 80/20 splits: test ROC-AUC averages 0.798 (LR) and 0.789 (RF), and our fixed split sits at only the 4th (LR) and 8th (RF) percentile of those 100 splits. So this particular split, chosen with `random_state = 42` before training, happens to be a hard one. That is why the nested CV value (≈ 0.80) is our main reported estimate. We reported the test numbers exactly as they came out.

**Q. What did the model learn?**
Steep, rugged watersheds are flash flood-prone: main channel slope, Melton index, relief, basin slope and HAND have the largest SHAP values and the highest correlations (0.43–0.54) with the label. Larger watersheds and higher TWI lower the risk. Rainfall features matter less here because all watersheds share the same regional climate. The original paper reports the same key factors.

**Q. Is 0.80 AUC good?**
For a 125-sample real-world hazard dataset it is reasonable: clearly above chance (0.5) and stable across folds. The source study reported lower error (about 10–15 %) with its own statistical method and the full set of variables, so our models are not better than the original research; they reproduce the same main drivers with a standard ML workflow. It is not good enough for an operational warning system, which is why we call it an educational decision-support prototype.

---

## Part F. Website and code questions

**Q. How does the website get a prediction?**
The form sends JSON to `POST /api/predict`. Flask validates each field (number, finite, within physical limits, sand + clay ≤ 100 %), loads the two saved `.joblib` pipelines, runs `predict_proba`, computes SHAP values, saves the result in SQLite, and returns JSON. JavaScript draws the result and the SHAP chart with Chart.js.

**Q. How do you ensure the website uses the same preprocessing as training?**
The saved model file is the whole pipeline (engineering → imputation → clipping → scaling → model). The feature list lives in one place (`config.py`) used by training, API and form. A test reloads the saved models and reproduces the exact test ROC-AUC in `metrics.json`.

**Q. Are the predictions or explanations hardcoded?**
No. Probabilities come from `predict_proba` of the saved models; explanation sentences are generated from the signs and sizes of the SHAP values for that input. Change any input and both change.

**Q. How are risk levels decided?**
Equal-width bands of the predicted probability: Low < 25 % ≤ Moderate < 50 % ≤ High < 75 % ≤ Very High. They are a communication aid set before training, not separately validated thresholds.

**Q. What database and why?**
SQLite: a file-based SQL database built into Python, no server needed; ideal for a single-user prototype. Table `predictions` stores time, inputs (JSON), both probabilities, risk level and agreement.

**Q. What testing did you do?**
74 automated pytest tests (data validation, preprocessing, model loading, metric reproduction, SHAP additivity, input validation, every API endpoint, every page and link) plus a Playwright browser run that clicks through the site, checks for JavaScript errors and takes screenshots.

**Q. Project folder structure?**
`train.py` (training), `app.py` (website), `config.py` (schema), `src/` (modules), `models/` (saved pipelines), `reports/` (metrics and figures), `templates/` and `static/` (frontend), `tests/`, `notebooks/`, `docs/`.

---

## Part G. Tricky questions

**Q. With 125 rows, isn't your model overfitting?**
We controlled it: few features, strong regularisation (C = 0.1 with L1), shallow trees (depth 3, min 5 samples per leaf), tuning by CV, and nested CV for an unbiased estimate. The gap between training-split CV (0.85) and nested CV (0.80) shows a small optimistic bias from tuning, which is exactly why we report nested CV.

**Q. Could the ID column leak the label?** (IDs of random watersheds often start with "Aleat_".)
Yes, it would leak, which is why the ID is never a model input. Only the 16 physical features are used.

**Q. The non-flashy watersheds were chosen randomly; is that a problem?**
It is the standard presence/pseudo-absence design in susceptibility mapping. The risk is label noise (a "non-flashy" watershed may have had an unreported flood). We mention it in the limitations.

**Q. Your Logistic Regression uses only 2 features. Then why ask the user for 16?**
The Random Forest uses all 16, and the website shows both models. L1 dropping the other features is itself a finding: in this region slope and ruggedness carry most of the signal.

**Q. Why is the Logistic Regression intercept 0?**
We used the `liblinear` solver, which regularises the intercept together with the coefficients, and `class_weight="balanced"` already makes the classes equally weighted, so the L1 penalty pushes the intercept to zero. With standardised inputs, an average watershed then gets probability 0.5.

**Q. Why not deep learning?**
125 rows is far too few for neural networks; they would overfit and be hard to explain. Classical models are the right tool here.

**Q. Can this predict tomorrow's flood?**
No. It predicts long-term susceptibility of a watershed. Forecasting a specific event needs event-level labels and real-time rainfall, which is future scope.

**Q. Did you use any synthetic data?**
No. Every row is from the published dataset.

---

## Part H. Short glossary

- **Watershed / catchment:** land area draining to one outlet.
- **Relief:** highest minus lowest elevation in the watershed.
- **Melton index:** relief / √area. High = steep, rugged, fast-responding basin.
- **HAND:** Height Above Nearest Drainage; how high land sits above the nearest stream.
- **TWI:** Topographic Wetness Index = ln(a / tan β); high where water accumulates (flat, large contributing area).
- **Drainage density:** total stream length / area.
- **Saturated hydraulic conductivity (Ksat):** how fast water moves through saturated soil; low Ksat → more runoff.
- **Convective rain:** short, intense thunderstorm rain, the typical trigger of flash floods.
- **P95:** 95th percentile (value exceeded only 5 % of the time).
