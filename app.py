"""Flask web application: Flash Flood Risk for Hilly Terrain.

Run:  python app.py      (after `python -m scripts.train_all`)
"""
from __future__ import annotations

import csv
import io
import json
import logging
import os
import time
from pathlib import Path

from flask import Flask, abort, jsonify, render_template, request, send_from_directory, Response

import config as C
from src.database import PredictionStore
from src.predictor import Predictor, ValidationError
from src.references import REFERENCES

REPORT_FILES = {"data_summary", "preprocessing", "classification", "ensemble", "tuning", "xai", "regression",
                "model_metadata"}

PAGES = [
    # endpoint, url, title, icon, group
    ("home", "/", "Home", "house", "Overview"),
    ("predict_page", "/predict", "Flood Prediction", "cloud-lightning-rain", "Overview"),
    ("dashboard", "/dashboard", "Analytics Dashboard", "speedometer2", "Overview"),
    ("history", "/history", "Prediction History", "clock-history", "Overview"),
    ("data_explorer", "/data-explorer", "Data Explorer", "table", "Unit I · Data"),
    ("preprocessing", "/preprocessing", "Data Preprocessing", "funnel", "Unit I · Data"),
    ("classification", "/classification", "Classification Studio", "diagram-3", "Unit II · Classification"),
    ("ensemble", "/ensemble", "Ensemble Learning", "collection", "Unit III · Ensembles & XAI"),
    ("tuning", "/tuning", "Hyperparameter Tuning", "sliders", "Unit III · Ensembles & XAI"),
    ("explainability", "/explainability", "Explainable AI", "lightbulb", "Unit III · Ensembles & XAI"),
    ("regression", "/regression", "Regression Studio", "graph-up", "Unit IV · Regression"),
    ("about", "/about", "About & Documentation", "info-circle", "Project"),
]


def create_app(db_path=None, testing=False):
    app = Flask(__name__)
    app.config["TESTING"] = testing
    app.json.sort_keys = False
    app.config["MAX_CONTENT_LENGTH"] = 64 * 1024
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")

    C.DATABASE_DIR.mkdir(parents=True, exist_ok=True)
    store = PredictionStore(db_path or C.DATABASE_PATH)
    predictor = Predictor()
    reports = {}

    def report(name):
        if name not in reports:
            p = C.REPORTS_DIR / f"{name}.json"
            reports[name] = json.loads(p.read_text())
        return reports[name]

    app.extensions["store"] = store
    app.extensions["predictor"] = predictor

    @app.context_processor
    def inject_globals():
        meta = report("model_metadata")
        return {"PAGES": PAGES, "DISCLAIMER": C.DISCLAIMER, "META": meta, "DEVELOPER": C.DEVELOPER,
                "REFERENCES": REFERENCES,
                "FEATURE_LABELS": {f: m["label"] for f, m in C.FEATURE_META.items()}}

    # ------------------------------------------------------------------ pages
    def page(template, **kw):
        return render_template(template, **kw)

    @app.route("/")
    def home():
        meta = report("model_metadata")
        ds = report("data_summary")
        n_models = (len(report("classification")["models"]) + len(report("ensemble")["models"])
                    + len(report("tuning")["models"]) + len(report("regression")["models"]))
        return page("home.html", ds=ds, n_models=n_models, n_predictions=store.stats()["total"])

    @app.route("/predict")
    def predict_page():
        return page("predict.html", features=C.FEATURE_META, numeric=C.NUMERIC_FEATURES,
                    categorical=C.CATEGORICAL_FEATURES, categories=C.CATEGORY_VALUES, ranges=C.FEATURE_RANGES)

    for endpoint, url, title, icon, group in PAGES:
        if endpoint in ("home", "predict_page"):
            continue
        tmpl = f"{endpoint}.html"
        app.add_url_rule(url, endpoint, (lambda t=tmpl: page(t)))

    @app.route("/figures/<path:name>")
    def figures(name):
        if not name.endswith(".png"):
            abort(404)
        return send_from_directory(C.FIGURES_DIR, name, max_age=300)

    # -------------------------------------------------------------------- API
    @app.get("/api/health")
    def api_health():
        return jsonify({"status": "ok", "model": predictor.model_name,
                        "regressor": predictor.meta["regressor"]["selected_model"],
                        "trained_at_utc": predictor.meta["trained_at_utc"], "predictions_stored": store.stats()["total"]})

    @app.get("/api/schema")
    def api_schema():
        return jsonify({"features": {f: {**C.FEATURE_META[f],
                                         "type": "number" if f in C.NUMERIC_FEATURES else "category",
                                         "range": C.FEATURE_RANGES.get(f),
                                         "choices": C.CATEGORY_VALUES.get(f)} for f in C.INPUT_FEATURES},
                        "risk_labels": C.RISK_LABELS})

    @app.get("/api/reports/<name>")
    def api_report(name):
        if name not in REPORT_FILES:
            return jsonify({"error": f"Unknown report '{name}'."}), 404
        return jsonify(report(name))

    def _json_body():
        data = request.get_json(silent=True)
        if data is None:
            raise ValidationError({"_": "Request body must be valid JSON with Content-Type application/json."})
        return data

    @app.post("/api/predict")
    def api_predict():
        t0 = time.perf_counter()
        try:
            data = _json_body()
            res = predictor.predict(data, explain=True)
        except ValidationError as e:
            return jsonify({"error": "Invalid input", "fields": e.errors}), 400
        site = data.get("site_name")
        site = str(site).strip()[:80] if site else None
        if data.get("save", True):
            res["history_id"] = store.add(inputs=res["inputs"], risk_level=res["risk_level"],
                                          probabilities=res["probabilities"],
                                          flood_probability=res["flood_probability"], runoff_mm=res["runoff_mm"],
                                          model_name=res["model_name"], top_factors=res.get("top_factors", []),
                                          explanation=res.get("explanation"), site_name=site)
        res["elapsed_ms"] = round((time.perf_counter() - t0) * 1000, 1)
        return jsonify(res)

    @app.post("/api/explain/lime")
    def api_lime():
        try:
            return jsonify(predictor.lime(_json_body()))
        except ValidationError as e:
            return jsonify({"error": "Invalid input", "fields": e.errors}), 400

    @app.get("/api/history")
    def api_history():
        try:
            limit = min(max(int(request.args.get("limit", 50)), 1), 500)
            offset = max(int(request.args.get("offset", 0)), 0)
        except ValueError:
            return jsonify({"error": "limit and offset must be integers"}), 400
        risk = request.args.get("risk") or None
        if risk and risk not in C.RISK_LABELS:
            return jsonify({"error": f"risk must be one of {C.RISK_LABELS}"}), 400
        rows, total = store.list(limit, offset, risk)
        return jsonify({"items": rows, "total": total, "limit": limit, "offset": offset})

    @app.get("/api/history/<int:pid>")
    def api_history_item(pid):
        row = store.get(pid)
        return (jsonify(row), 200) if row else (jsonify({"error": "Not found"}), 404)

    @app.delete("/api/history/<int:pid>")
    def api_history_delete(pid):
        return (jsonify({"deleted": pid}), 200) if store.delete(pid) else (jsonify({"error": "Not found"}), 404)

    @app.delete("/api/history")
    def api_history_clear():
        return jsonify({"deleted": store.clear()})

    @app.get("/api/history/export.csv")
    def api_history_export():
        buf = io.StringIO()
        w = csv.writer(buf)
        w.writerow(["id", "created_at_utc", "site_name", *C.INPUT_FEATURES, "risk_level",
                    *[f"p_{l.lower().replace(' ', '_')}" for l in C.RISK_LABELS], "flood_probability",
                    "runoff_mm", "model_name", "top_factors"])
        for r in store.all():
            w.writerow([r["id"], r["created_at"], r["site_name"] or "", *[r["inputs"].get(f) for f in C.INPUT_FEATURES],
                        r["risk_level"], *[r["probabilities"].get(l) for l in C.RISK_LABELS], r["flood_probability"],
                        r["runoff_mm"], r["model_name"], ";".join(r["top_factors"])])
        return Response(buf.getvalue(), mimetype="text/csv",
                        headers={"Content-Disposition": "attachment; filename=flash_flood_prediction_history.csv"})

    @app.get("/api/dashboard/stats")
    def api_dashboard():
        s = store.stats()
        meta = report("model_metadata")
        s["model"] = {"classifier": meta["classifier"]["selected_model"],
                      "test_metrics": meta["classifier"]["test_metrics"],
                      "regressor": meta["regressor"]["selected_model"],
                      "regressor_test_metrics": meta["regressor"]["test_metrics"],
                      "ranking": meta["classifier"]["ranking"]}
        return jsonify(s)

    # ---------------------------------------------------------------- errors
    @app.errorhandler(404)
    def not_found(e):
        if request.path.startswith("/api/"):
            return jsonify({"error": "Not found"}), 404
        return render_template("error.html", code=404, message="The page you were looking for does not exist."), 404

    @app.errorhandler(405)
    def method_not_allowed(e):
        if request.path.startswith("/api/"):
            return jsonify({"error": "Method not allowed"}), 405
        return render_template("error.html", code=405, message="Method not allowed."), 405

    @app.errorhandler(413)
    def too_large(e):
        return jsonify({"error": "Request body too large"}), 413

    @app.errorhandler(500)
    def server_error(e):
        app.logger.exception("Server error")
        if request.path.startswith("/api/"):
            return jsonify({"error": "Internal server error"}), 500
        return render_template("error.html", code=500, message="Something went wrong on the server."), 500

    return app


if __name__ == "__main__":
    port = int(os.environ.get("PORT", 5000))
    create_app().run(host="127.0.0.1", port=port, debug=False)
