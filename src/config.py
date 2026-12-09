"""Project-wide configuration, schema definitions, and target-creation weights."""

from pathlib import Path

RANDOM_STATE: int = 42
TEST_SIZE: float = 0.2

PROJECT_ROOT: Path = Path(__file__).resolve().parent.parent
DATA_RAW_PATH: Path = PROJECT_ROOT / "data" / "raw" / "survey.csv"
DATA_PROCESSED_PATH: Path = PROJECT_ROOT / "data" / "processed" / "cleaned_survey.csv"
MODELS_DIR: Path = PROJECT_ROOT / "models"
REPORTS_DIR: Path = PROJECT_ROOT / "reports"
FIGURES_DIR: Path = REPORTS_DIR / "figures"

CLASSIFIER_PATH: Path = MODELS_DIR / "classifier_pipeline.joblib"
REGRESSOR_PATH: Path = MODELS_DIR / "regressor_pipeline.joblib"
METADATA_PATH: Path = MODELS_DIR / "model_metadata.json"

# Columns dropped during cleaning (identifier/free-text/US-only sparse field)
DROP_COLS: list[str] = ["Timestamp", "comments", "state"]

# Top countries kept explicitly; remaining countries grouped into "Other"
TOP_COUNTRIES: list[str] = [
    "United States",
    "United Kingdom",
    "Canada",
    "Germany",
    "Netherlands",
    "Ireland",
    "Australia",
    "France",
]

# ---------------------------------------------------------------------------
# Anti-leakage column split
# ---------------------------------------------------------------------------
# Score-building columns: used ONLY to derive the 0-10 Mental Health Risk Score
# and 3-class Risk Level (Low / Medium / High). Never fed as model inputs.
SCORE_BUILDING_COLS: list[str] = [
    "treatment",
    "family_history",
    "mental_health_consequence",
    "obs_consequence",
    "mental_vs_physical",
]

SCORE_WEIGHTS: dict[str, dict[str, float]] = {
    "treatment": {"No": 0.0, "Yes": 3.0},
    "family_history": {"No": 0.0, "Yes": 2.0},
    "mental_health_consequence": {"No": 0.0, "Maybe": 1.0, "Yes": 2.0},
    "obs_consequence": {"No": 0.0, "Yes": 1.5},
    "mental_vs_physical": {"Yes": 0.0, "Don't know": 0.75, "No": 1.5},
}

# Bins on [0, 10] -> Low [0, 3.25], Medium (3.25, 6.25], High (6.25, 10.0]
RISK_BINS: list[float] = [-0.01, 3.25, 6.25, 10.01]
RISK_LABELS: list[str] = ["Low", "Medium", "High"]

# Model input features (strictly disjoint from SCORE_BUILDING_COLS)
ORDINAL_CATEGORY_ORDER: dict[str, list[str]] = {
    "work_interfere": ["Never", "Unknown", "Rarely", "Sometimes", "Often"],
    "no_employees": [
        "1-5",
        "6-25",
        "26-100",
        "100-500",
        "500-1000",
        "More than 1000",
    ],
    "leave": [
        "Very easy",
        "Somewhat easy",
        "Don't know",
        "Somewhat difficult",
        "Very difficult",
    ],
    "benefits": ["No", "Don't know", "Yes"],
    "care_options": ["No", "Not sure", "Yes"],
    "wellness_program": ["No", "Don't know", "Yes"],
    "seek_help": ["No", "Don't know", "Yes"],
    "anonymity": ["No", "Don't know", "Yes"],
    "phys_health_consequence": ["No", "Maybe", "Yes"],
    "coworkers": ["No", "Some of them", "Yes"],
    "supervisor": ["No", "Some of them", "Yes"],
    "mental_health_interview": ["No", "Maybe", "Yes"],
    "phys_health_interview": ["No", "Maybe", "Yes"],
}

ORDINAL_FEATURES: list[str] = list(ORDINAL_CATEGORY_ORDER.keys())

NOMINAL_FEATURES: list[str] = [
    "Gender",
    "Country",
    "self_employed",
    "remote_work",
    "tech_company",
]

NUMERIC_FEATURES: list[str] = ["Age"]

ALL_INPUT_FEATURES: list[str] = (
    NUMERIC_FEATURES + ORDINAL_FEATURES + NOMINAL_FEATURES
)
