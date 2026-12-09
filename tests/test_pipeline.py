"""End-to-end verification tests for preprocessing, models, inference, and FastAPI app."""

from __future__ import annotations

import json
from pydantic import ValidationError
import pandas as pd
import pytest

from api.index import (
    PUBLIC_DIR,
    SurveyInput,
    app,
    get_metadata,
    health_check,
    predict_endpoint,
)
from src.config import (
    CLASSIFIER_PATH,
    DATA_PROCESSED_PATH,
    DATA_RAW_PATH,
    METADATA_PATH,
    REGRESSOR_PATH,
    RISK_LABELS,
    SCORE_BUILDING_COLS,
)
from src.predict import predict_risk
from src.preprocess import clean_data, validate_no_leakage


def test_cleaned_dataset_integrity() -> None:
    raw_df = pd.read_csv(DATA_RAW_PATH)
    cleaned = clean_data(raw_df)
    assert cleaned["Age"].between(18, 70).all()
    assert set(cleaned["Gender"].unique()).issubset({"Male", "Female", "Other"})
    assert cleaned.isnull().sum().sum() == 0

    processed = pd.read_csv(DATA_PROCESSED_PATH)
    assert processed["risk_score"].between(0.0, 10.0).all()
    assert set(processed["risk_level"].unique()).issubset(set(RISK_LABELS))


def test_no_target_leakage_and_artifact_sizes() -> None:
    metadata = json.loads(METADATA_PATH.read_text(encoding="utf-8"))
    kept = metadata["kept_features"]
    validate_no_leakage(kept)
    assert set(kept).isdisjoint(set(SCORE_BUILDING_COLS))

    assert CLASSIFIER_PATH.exists() and REGRESSOR_PATH.exists()
    assert CLASSIFIER_PATH.stat().st_size < 50 * 1024 * 1024
    assert REGRESSOR_PATH.stat().st_size < 50 * 1024 * 1024


def test_predict_risk_output_schema() -> None:
    sample = {
        "Age": 29,
        "Gender": "Female",
        "Country": "United States",
        "work_interfere": "Often",
        "no_employees": "100-500",
        "leave": "Very difficult",
        "benefits": "No",
        "care_options": "No",
        "seek_help": "No",
        "anonymity": "No",
        "phys_health_consequence": "Yes",
        "coworkers": "No",
        "supervisor": "No",
        "mental_health_interview": "No",
        "phys_health_interview": "No",
        "tech_company": "Yes",
    }
    res = predict_risk(sample)
    assert res["risk_level"] in RISK_LABELS
    assert 0.0 <= res["risk_score"] <= 10.0
    assert abs(sum(res["class_probabilities"].values()) - 1.0) < 0.02
    assert "not a medical or clinical diagnosis" in res["disclaimer"].lower()
    assert len(res["wellness_suggestion"]) > 20


def test_fastapi_routes_and_frontend_assets() -> None:
    route_paths = {getattr(r, "path", None) for r in app.routes}
    for expected in ("/health", "/api/health", "/api/metadata", "/predict", "/api/predict"):
        assert expected in route_paths

    assert (PUBLIC_DIR / "index.html").exists()
    assert (PUBLIC_DIR / "styles.css").exists()
    assert (PUBLIC_DIR / "app.js").exists()
    assert "Mental Health Score Prediction" in (PUBLIC_DIR / "index.html").read_text(encoding="utf-8")

    health = health_check()
    assert health["status"] == "ok"

    meta = get_metadata()
    assert "kept_features" in meta

    low_payload = SurveyInput(
        Age=34,
        Gender="Male",
        Country="United States",
        work_interfere="Never",
        no_employees="26-100",
        leave="Very easy",
        benefits="Yes",
        care_options="Yes",
        seek_help="Yes",
        anonymity="Yes",
        phys_health_consequence="No",
        coworkers="Yes",
        supervisor="Yes",
        mental_health_interview="Maybe",
        phys_health_interview="Yes",
        tech_company="Yes",
    )
    pred = predict_endpoint(low_payload)
    assert pred["risk_level"] in RISK_LABELS
    assert 0.0 <= pred["risk_score"] <= 10.0

    with pytest.raises(ValidationError):
        SurveyInput(Age=12)
