# Final report

**What was built:** a complete supervised ML web application, "Flash Flood Risk for Hilly Terrain". Flask backend + JSON API, 8-section themed website (Dashboard, Dataset, Preprocessing, Models & Evaluation, Predict Risk, Explainability, History, About & Method), SQLite prediction history with CSV export, reproducible training script, 2 executed notebooks, 74 automated tests, screenshots, README, dataset documentation, viva guide and research paper draft.

**Dataset (real, labelled):** Martinez, Velásquez & Carvajal (2026), Zenodo doi:10.5281/zenodo.22099657, CC BY 4.0. 125 Andean watersheds (Colombia), 54 terrain/soil/radar-rainfall variables; label = documented flash flood events 2012–2022 (68) vs randomly selected watersheds with none (57). 16 features used. No synthetic data.

**Models trained:** Logistic Regression (best C = 0.1, L1) and Random Forest (500 trees, depth 3, min leaf 5), both in leak-free pipelines, tuned with GridSearchCV.

**Actual results (ROC-AUC):**

| | Repeated CV (train) | Nested CV | Held-out test (25) |
|---|---|---|---|
| Logistic Regression | 0.849 ± 0.081 | 0.798 ± 0.074 | 0.636 |
| Random Forest | 0.825 ± 0.086 | 0.803 ± 0.071 | 0.662 |

Nested-CV F1: LR 0.739, RF 0.819. The fixed 25-watershed test split is a hard one (4th/8th percentile of 100 random splits), so nested CV is the main estimate. Main drivers: main channel slope, Melton index, relief, basin slope.

**How to run:**

```
python -m venv venv && venv\Scripts\activate   (macOS/Linux: source venv/bin/activate)
pip install -r requirements.txt
python app.py            # open http://127.0.0.1:5000 (models are already trained)
python train.py          # optional: retrain (~5 min)
python -m pytest -q      # 74 tests
```

**Known limitations:** small sample (125), single region (Colombian Andes), susceptibility not event forecasting, possible label noise in "non-flashy" watersheds, no regression task (no measured continuous target in the data), risk bands are equal-width probability bands. Educational prototype, not an official warning system.

**Verification done:** clean virtual environment install from requirements.txt; all 74 tests pass; every page and link checked; browser run with no JavaScript console errors; no horizontal scrolling on a phone-sized screen.
