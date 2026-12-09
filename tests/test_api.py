"""Automated API tests for FastAPI propensity scoring deployment."""

from pathlib import Path

from fastapi.testclient import TestClient

from app.main import app

client = TestClient(app)

TEMPLATE_CSV = Path(__file__).resolve().parent.parent / "data" / "template_nasabah_baru.csv"


def test_health_and_model_info():
    r_health = client.get("/health")
    assert r_health.status_code == 200
    h = r_health.json()
    assert h["status"] == "ok"
    assert h["model_loaded"] is True
    assert h["optimal_threshold"] == 0.19
    assert h["feature_count"] == 15

    r_info = client.get("/model-info")
    assert r_info.status_code == 200
    info = r_info.json()
    assert info["model_name"] == "HistGradientBoostingClassifier"
    assert "tier_cutoffs" in info


def test_dashboard_html_served():
    r = client.get("/")
    assert r.status_code == 200
    assert "Dashboard Scoring Prioritas Panggilan Telemarketing" in r.text


def test_predict_single_high_and_low_profiles():
    high_profile = {
        "age": 51,
        "job": "management",
        "marital": "married",
        "education": "tertiary",
        "default": "no",
        "balance": 469,
        "housing": "no",
        "loan": "no",
        "contact": "cellular",
        "day": 15,
        "month": "apr",
        "campaign": 1,
        "pdays": 181,
        "previous": 2,
        "poutcome": "success",
    }
    r_high = client.post("/predict", json=high_profile)
    assert r_high.status_code == 200
    d_high = r_high.json()
    assert d_high["propensity_score"] == 0.8418
    assert d_high["recommended_call"] is True
    assert d_high["operational_tier"] == "Tier 1 (Top 20%)"

    low_profile = {
        "age": 40,
        "job": "blue-collar",
        "marital": "married",
        "education": "primary",
        "default": "no",
        "balance": 640,
        "housing": "yes",
        "loan": "yes",
        "contact": "unknown",
        "day": 8,
        "month": "may",
        "campaign": 2,
        "pdays": -1,
        "previous": 0,
        "poutcome": "unknown",
    }
    r_low = client.post("/predict", json=low_profile)
    assert r_low.status_code == 200
    d_low = r_low.json()
    assert d_low["propensity_score"] == 0.0262
    assert d_low["recommended_call"] is False
    assert d_low["operational_tier"] == "Tier 3 (Sisa 60%)"


def test_predict_csv_batch_json_and_csv_download():
    with TEMPLATE_CSV.open("rb") as f:
        r_json = client.post("/predict-batch", files={"file": ("template.csv", f, "text/csv")})
    assert r_json.status_code == 200
    body = r_json.json()
    assert body["summary"]["total_customers"] == 5
    assert body["summary"]["recommended_call_count"] == 3
    scores = [row["propensity_score"] for row in body["results"]]
    assert scores == sorted(scores, reverse=True)
    assert scores[0] == 0.8418

    with TEMPLATE_CSV.open("rb") as f:
        r_csv = client.post("/predict-batch?format=csv", files={"file": ("template.csv", f, "text/csv")})
    assert r_csv.status_code == 200
    assert "text/csv" in r_csv.headers["content-type"]
    assert "propensity_score" in r_csv.text


def test_predict_batch_rejects_missing_columns_and_drops_duration():
    bad_csv = b"age,job\n40,management\n"
    r_bad = client.post("/predict-batch", files={"file": ("bad.csv", bad_csv, "text/csv")})
    assert r_bad.status_code == 400
    assert "Kolom wajib tidak ditemukan" in r_bad.json()["detail"]

    csv_with_duration = (
        "age;job;marital;education;default;balance;housing;loan;contact;day;month;duration;campaign;pdays;previous;poutcome;y\n"
        "51;management;married;tertiary;no;469;no;no;cellular;15;apr;999;1;181;2;success;yes\n"
    ).encode("utf-8")
    r_drop = client.post("/predict-batch", files={"file": ("raw.csv", csv_with_duration, "text/csv")})
    assert r_drop.status_code == 200
    summary = r_drop.json()["summary"]
    assert set(summary["dropped_ex_post_columns"]) == {"duration", "y"}
    assert r_drop.json()["results"][0]["propensity_score"] == 0.8418
