"""API endpoints, history database and error handling."""
import csv
import io

import config


def test_health(client):
    r = client.get("/api/health")
    assert r.status_code == 200 and r.get_json()["status"] == "ok"


def test_metadata_schema_matches_training(client):
    meta = client.get("/api/metadata").get_json()
    assert [f["name"] for f in meta["features"]] == config.FEATURE_NAMES


def test_metrics_and_dataset_endpoints(client):
    assert client.get("/api/metrics").get_json()["selected_model"] in config.MODEL_FILES
    s = client.get("/api/dataset/summary").get_json()
    assert s["rows_after_cleaning"] == 125
    rows = client.get("/api/dataset/rows").get_json()
    assert len(rows["rows"]) == 125 and rows["columns"][0] == config.ID_COL


def test_predict_saves_history_and_exports(client, example):
    r = client.post("/api/predict", json={**example, "label": "unit test"})
    assert r.status_code == 200
    body = r.get_json()
    assert body["history_id"] == 1 and body["risk_level"] in {"Low", "Moderate", "High", "Very High"}
    hist = client.get("/api/history").get_json()
    assert len(hist) == 1 and hist[0]["label"] == "unit test"
    assert abs(hist[0]["probability"] - body["probability"]) < 1e-12
    stats = client.get("/api/history/stats").get_json()
    assert stats["total"] == 1
    csv_resp = client.get("/api/history/export.csv")
    assert csv_resp.status_code == 200 and csv_resp.mimetype == "text/csv"
    rows = list(csv.DictReader(io.StringIO(csv_resp.data.decode())))
    assert rows[0]["label"] == "unit test" and float(rows[0]["basin_slope_pct"]) == example["basin_slope_pct"]


def test_predict_without_saving(client, example):
    r = client.post("/api/predict", json={**example, "save": False})
    assert r.status_code == 200 and "history_id" not in r.get_json()
    assert client.get("/api/history").get_json() == []


def test_predict_validation_error(client, example):
    r = client.post("/api/predict", json={**example, "relief_m": "high"})
    assert r.status_code == 422
    assert "relief_m" in r.get_json()["fields"]


def test_predict_requires_json(client):
    r = client.post("/api/predict", data="not json", content_type="text/plain")
    assert r.status_code == 400


def test_delete_and_clear_history(client, example):
    ids = [client.post("/api/predict", json=example).get_json()["history_id"] for _ in range(3)]
    assert client.delete(f"/api/history/{ids[0]}").status_code == 200
    assert client.delete(f"/api/history/{ids[0]}").status_code == 404
    assert len(client.get("/api/history").get_json()) == 2
    assert client.delete("/api/history").get_json()["deleted"] == 2
    assert client.get("/api/history").get_json() == []


def test_api_404_and_405(client):
    assert client.get("/api/nope").status_code == 404
    assert client.get("/api/predict").status_code == 405
