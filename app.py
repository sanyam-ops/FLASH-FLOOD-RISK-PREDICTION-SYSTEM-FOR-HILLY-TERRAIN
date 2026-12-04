"""Flask web application: pages + JSON API.

Run:  python app.py      (then open http://127.0.0.1:5000)
"""
from __future__ import annotations

import csv
import io
import json
import logging

from flask import Flask, jsonify, render_template, request, send_from_directory, Response

import config
from src import database
from src.predictor import InputValidationError, get_predictor

log = logging.getLogger("flashflood")

PAGES = [
    ("index", "/", "Dashboard", "speedometer2"),
    ("dataset", "/dataset", "Dataset", "table"),
    ("preprocessing", "/preprocessing", "Preprocessing", "funnel"),
    ("models", "/models", "Models & Evaluation", "diagram-3"),
    ("predict", "/predict", "Predict Risk", "cloud-lightning-rain"),
    ("explain", "/explain", "Explainability", "lightbulb"),
    ("history", "/history", "History", "clock-history"),
    ("about", "/about", "About & Method", "info-circle"),
]


def _load_json(path):
    return json.loads(path.read_text())


def create_app(db_path=None, testing: bool = False) -> Flask:
    app = Flask(__name__)
    app.config["DB_PATH"] = str(db_path or config.DATABASE_PATH)
    app.config["TESTING"] = testing
    app.config["JSON_SORT_KEYS"] = False

    missing = [p for p in (config.METADATA_FILE, config.METRICS_FILE, config.DATA_SUMMARY_FILE,
                           *config.MODEL_FILES.values()) if not p.exists()]
    if missing:
        raise RuntimeError(f"Trained artefacts missing: {[str(m) for m in missing]}. Run `python train.py` first.")

    config.DATABASE_DIR.mkdir(parents=True, exist_ok=True)
    database.init_db(app.config["DB_PATH"])
    metadata = _load_json(config.METADATA_FILE)
    metrics = _load_json(config.METRICS_FILE)
    summary = _load_json(config.DATA_SUMMARY_FILE)

    @app.context_processor
    def inject_globals():
        return {"pages": PAGES, "app_title": config.APP_TITLE, "meta": metadata,
                "model_labels": config.MODEL_LABELS, "developer": config.DEVELOPER,
                "dataset_info": config.DATASET_INFO}

    # ------------------------------------------------------------ pages
    @app.route("/")
    def index():
        sel = metadata["selected_model"]
        return render_template("index.html", page="index", metrics=metrics, summary=summary, selected=sel)

    @app.route("/dataset")
    def dataset():
        return render_template("dataset.html", page="dataset", summary=summary)

    @app.route("/preprocessing")
    def preprocessing():
        return render_template("preprocessing.html", page="preprocessing", summary=summary, metrics=metrics)

    @app.route("/models")
    def models():
        return render_template("models.html", page="models", metrics=metrics)

    @app.route("/predict")
    def predict_page():
        return render_template("predict.html", page="predict")

    @app.route("/explain")
    def explain():
        return render_template("explain.html", page="explain", metrics=metrics)

    @app.route("/history")
    def history():
        return render_template("history.html", page="history")

    @app.route("/about")
    def about():
        return render_template("about.html", page="about", metrics=metrics, summary=summary)

    @app.route("/figures/<path:name>")
    def figures(name):
        return send_from_directory(config.FIGURES_DIR, name)

    # ------------------------------------------------------------ API
    @app.get("/api/health")
    def api_health():
        get_predictor()
        return jsonify({"status": "ok", "models_loaded": list(config.MODEL_FILES)})

    @app.get("/api/metadata")
    def api_metadata():
        return jsonify(metadata)

    @app.get("/api/metrics")
    def api_metrics():
        return jsonify(metrics)

    @app.get("/api/dataset/summary")
    def api_dataset_summary():
        return jsonify(summary)

    @app.get("/api/dataset/rows")
    def api_dataset_rows():
        import pandas as pd
        df = pd.read_csv(config.CLEAN_DATA_FILE, dtype={config.ID_COL: str})
        cols = [config.ID_COL] + config.FEATURE_NAMES + [config.TARGET]
        return jsonify({"columns": cols, "rows": json.loads(df[cols].round(3).to_json(orient="values"))})

    @app.post("/api/predict")
    def api_predict():
        payload = request.get_json(silent=True)
        if payload is None:
            return jsonify({"error": "Request body must be JSON.", "fields": {}}), 400
        try:
            result = get_predictor().predict(payload)
        except InputValidationError as exc:
            return jsonify({"error": "Some inputs are invalid.", "fields": exc.errors}), 422
        if payload.get("save", True):
            result["history_id"] = database.save_prediction(app.config["DB_PATH"], result, payload.get("label"))
        return jsonify(result)

    @app.get("/api/history")
    def api_history():
        return jsonify(database.list_predictions(app.config["DB_PATH"]))

    @app.get("/api/history/stats")
    def api_history_stats():
        return jsonify(database.stats(app.config["DB_PATH"]))

    @app.delete("/api/history/<int:pred_id>")
    def api_history_delete(pred_id):
        if not database.delete_prediction(app.config["DB_PATH"], pred_id):
            return jsonify({"error": "Not found"}), 404
        return jsonify({"deleted": pred_id})

    @app.delete("/api/history")
    def api_history_clear():
        return jsonify({"deleted": database.clear_predictions(app.config["DB_PATH"])})

    @app.get("/api/history/export.csv")
    def api_history_export():
        rows = database.list_predictions(app.config["DB_PATH"], limit=100000)
        buf = io.StringIO()
        w = csv.writer(buf)
        w.writerow(["id", "created_at_utc", "label", "risk_level", "primary_model", "probability",
                    "predicted_label", "lr_probability", "rf_probability", "models_agree", *config.FEATURE_NAMES])
        for r in rows:
            w.writerow([r["id"], r["created_at"], r["label"] or "", r["risk_level"], r["primary_model"],
                        round(r["probability"], 4), r["predicted_label"], round(r["lr_probability"], 4),
                        round(r["rf_probability"], 4), r["models_agree"],
                        *[r["inputs"].get(f) for f in config.FEATURE_NAMES]])
        return Response(buf.getvalue(), mimetype="text/csv",
                        headers={"Content-Disposition": "attachment; filename=prediction_history.csv"})

    # ------------------------------------------------------------ errors
    @app.errorhandler(404)
    def not_found(e):
        if request.path.startswith("/api/"):
            return jsonify({"error": "Not found"}), 404
        return render_template("error.html", page=None, code=404, message="Page not found."), 404

    @app.errorhandler(405)
    def method_not_allowed(e):
        return jsonify({"error": "Method not allowed"}), 405

    @app.errorhandler(500)
    def server_error(e):
        log.exception("Server error")
        if request.path.startswith("/api/"):
            return jsonify({"error": "Internal server error"}), 500
        return render_template("error.html", page=None, code=500, message="Something went wrong."), 500

    return app


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    create_app().run(host="127.0.0.1", port=5000, debug=False)
