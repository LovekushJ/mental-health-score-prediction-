"""Inference helper for Mental Health Score Prediction."""

from __future__ import annotations

from functools import lru_cache
import json
from typing import Any
import joblib
import numpy as np
import pandas as pd

from src.config import CLASSIFIER_PATH, METADATA_PATH, REGRESSOR_PATH, RISK_LABELS
from src.preprocess import group_country, standardize_gender

DISCLAIMER_TEXT: str = (
    "Disclaimer: This tool is a statistical screening aid based on survey patterns, "
    "not a medical or clinical diagnosis. Please consult a qualified healthcare or "
    "mental health professional for clinical evaluation or urgent support."
)


@lru_cache(maxsize=1)
def load_artifacts() -> tuple[Any, Any, dict[str, Any]]:
    """Load and cache trained classifier, regressor, and metadata."""
    cls_pipe = joblib.load(CLASSIFIER_PATH)
    reg_pipe = joblib.load(REGRESSOR_PATH)
    metadata = json.loads(METADATA_PATH.read_text(encoding="utf-8"))
    return cls_pipe, reg_pipe, metadata


def _build_wellness_suggestion(risk_level: str, record: dict[str, Any]) -> str:
    """Create tailored, practical wellness guidance based on risk level and inputs."""
    tips: list[str] = []

    if risk_level == "High":
        tips.append(
            "Your workplace and interference indicators suggest elevated mental health strain. "
            "Consider scheduling a confidential check-in with a licensed counselor or physician."
        )
    elif risk_level == "Medium":
        tips.append(
            "Moderate risk signals detected. Proactive stress management, regular rest, and "
            "early check-ins with support resources can prevent escalation."
        )
    else:
        tips.append(
            "Current indicators align with lower estimated risk. Continue maintaining healthy "
            "work boundaries, restorative sleep, and supportive social connections."
        )

    if record.get("work_interfere") in {"Often", "Sometimes"}:
        tips.append(
            "Because mental health is affecting work flow, explore workload pacing, protected "
            "focus blocks, or flexible scheduling."
        )

    if record.get("care_options") in {"No", "Not sure"} or record.get("benefits") == "Don't know":
        tips.append(
            "Review your employer's health benefits or Employee Assistance Program (EAP) — "
            "confidential counseling sessions are often available even when not widely advertised."
        )

    if record.get("leave") in {"Somewhat difficult", "Very difficult"}:
        tips.append(
            "If taking medical leave feels challenging, check formal HR leave policies or "
            "confidential national/community mental health helplines."
        )

    return " ".join(tips)


def normalize_input(payload: dict[str, Any], kept_features: list[str]) -> dict[str, Any]:
    """Sanitize and align incoming user payload to the model's kept feature schema."""
    age_raw = payload.get("Age", 31)
    try:
        age = int(round(float(age_raw)))
    except (TypeError, ValueError):
        age = 31
    age = max(18, min(70, age))

    normalized: dict[str, Any] = {
        "Age": age,
        "Gender": standardize_gender(payload.get("Gender", "Male")),
        "Country": group_country(payload.get("Country", "United States")),
        "work_interfere": str(payload.get("work_interfere", "Unknown")),
        "no_employees": str(payload.get("no_employees", "26-100")),
        "leave": str(payload.get("leave", "Don't know")),
        "benefits": str(payload.get("benefits", "Don't know")),
        "care_options": str(payload.get("care_options", "Not sure")),
        "seek_help": str(payload.get("seek_help", "Don't know")),
        "anonymity": str(payload.get("anonymity", "Don't know")),
        "phys_health_consequence": str(payload.get("phys_health_consequence", "No")),
        "coworkers": str(payload.get("coworkers", "Some of them")),
        "supervisor": str(payload.get("supervisor", "Yes")),
        "mental_health_interview": str(payload.get("mental_health_interview", "No")),
        "phys_health_interview": str(payload.get("phys_health_interview", "Maybe")),
        "tech_company": str(payload.get("tech_company", "Yes")),
    }
    return {col: normalized[col] for col in kept_features}


def predict_risk(payload: dict[str, Any]) -> dict[str, Any]:
    """Predict 0-10 mental health risk score, Low/Medium/High level, and wellness advice."""
    cls_pipe, reg_pipe, metadata = load_artifacts()
    kept_features: list[str] = metadata["kept_features"]

    record = normalize_input(payload, kept_features)
    input_df = pd.DataFrame([record], columns=kept_features)

    # Classification prediction and calibrated class probabilities
    raw_proba = cls_pipe.predict_proba(input_df)[0]
    cls_classes = list(cls_pipe.classes_)
    probabilities = {
        label: round(float(raw_proba[cls_classes.index(label)]), 4)
        for label in RISK_LABELS
    }
    risk_level = str(cls_pipe.predict(input_df)[0])

    # Regression prediction bounded to [0, 10]
    raw_score = float(reg_pipe.predict(input_df)[0])
    risk_score = round(float(np.clip(raw_score, 0.0, 10.0)), 2)

    return {
        "risk_level": risk_level,
        "risk_score": risk_score,
        "max_score": 10.0,
        "class_probabilities": probabilities,
        "wellness_suggestion": _build_wellness_suggestion(risk_level, record),
        "disclaimer": DISCLAIMER_TEXT,
        "models_used": {
            "classifier": metadata["best_classifier"],
            "regressor": metadata["best_regressor"],
        },
    }
