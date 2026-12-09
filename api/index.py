"""Vercel-ready FastAPI application for Mental Health Score Prediction."""

from __future__ import annotations

from pathlib import Path
import sys
from typing import Literal

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.predict import DISCLAIMER_TEXT, load_artifacts, predict_risk  # noqa: E402


class SurveyInput(BaseModel):
    """Validated survey input matching the leakage-free kept features."""

    Age: int = Field(default=31, ge=18, le=70)
    Gender: str = Field(default="Male")
    Country: str = Field(default="United States")
    work_interfere: Literal["Never", "Unknown", "Rarely", "Sometimes", "Often"] = "Sometimes"
    no_employees: Literal[
        "1-5", "6-25", "26-100", "100-500", "500-1000", "More than 1000"
    ] = "26-100"
    leave: Literal[
        "Very easy", "Somewhat easy", "Don't know", "Somewhat difficult", "Very difficult"
    ] = "Somewhat easy"
    benefits: Literal["No", "Don't know", "Yes"] = "Don't know"
    care_options: Literal["No", "Not sure", "Yes"] = "Not sure"
    seek_help: Literal["No", "Don't know", "Yes"] = "Don't know"
    anonymity: Literal["No", "Don't know", "Yes"] = "Don't know"
    phys_health_consequence: Literal["No", "Maybe", "Yes"] = "No"
    coworkers: Literal["No", "Some of them", "Yes"] = "Some of them"
    supervisor: Literal["No", "Some of them", "Yes"] = "Yes"
    mental_health_interview: Literal["No", "Maybe", "Yes"] = "No"
    phys_health_interview: Literal["No", "Maybe", "Yes"] = "Maybe"
    tech_company: Literal["Yes", "No"] = "Yes"


app = FastAPI(
    title="Mental Health Score Prediction API",
    description=(
        "Predicts a 0-10 Mental Health Risk Score and Low/Medium/High category "
        "from workplace and psychological survey indicators (screening aid only)."
    ),
    version="1.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/health")
@app.get("/api/health")
def health_check() -> dict[str, object]:
    """Return service health and verify model artifacts load cleanly."""
    _, _, metadata = load_artifacts()
    return {
        "status": "ok",
        "best_classifier": metadata["best_classifier"],
        "best_regressor": metadata["best_regressor"],
        "disclaimer": DISCLAIMER_TEXT,
    }


@app.get("/api/metadata")
def get_metadata() -> dict[str, object]:
    """Expose model metadata, metrics, and form options."""
    _, _, metadata = load_artifacts()
    return metadata


@app.post("/predict")
@app.post("/api/predict")
def predict_endpoint(payload: SurveyInput) -> dict[str, object]:
    """Run risk score regression and risk level classification."""
    return predict_risk(payload.model_dump())


PUBLIC_DIR = PROJECT_ROOT / "public"
if PUBLIC_DIR.exists():
    @app.get("/", include_in_schema=False)
    def serve_index() -> FileResponse:
        return FileResponse(PUBLIC_DIR / "index.html")

    app.mount("/", StaticFiles(directory=str(PUBLIC_DIR), html=True), name="public")
