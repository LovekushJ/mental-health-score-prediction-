"""Data inspection, cleaning, and target-score construction for OSMI 2014 survey."""

from __future__ import annotations

from pathlib import Path
import pandas as pd

from src.config import (
    ALL_INPUT_FEATURES,
    DATA_PROCESSED_PATH,
    DATA_RAW_PATH,
    DROP_COLS,
    RISK_BINS,
    RISK_LABELS,
    SCORE_BUILDING_COLS,
    SCORE_WEIGHTS,
    TOP_COUNTRIES,
)

MALE_TERMS: set[str] = {
    "male",
    "m",
    "make",
    "mal",
    "msle",
    "mail",
    "malr",
    "man",
    "maile",
    "cis male",
    "cis man",
    "male (cis)",
}

FEMALE_TERMS: set[str] = {
    "female",
    "f",
    "woman",
    "femake",
    "femail",
    "cis female",
    "female (cis)",
    "cis-female/femme",
    "trans-female",
    "female (trans)",
    "trans woman",
}


def inspect_raw_data(path: Path = DATA_RAW_PATH) -> pd.DataFrame:
    """Load the raw CSV and print schema, null counts, and categorical summaries."""
    df = pd.read_csv(path)
    print(f"Raw shape: {df.shape}")
    print(f"Exact duplicate rows: {df.duplicated().sum()}")
    summary = pd.DataFrame(
        {
            "dtype": df.dtypes.astype(str),
            "nulls": df.isnull().sum(),
            "nunique": df.nunique(dropna=False),
        }
    )
    print("\nColumn summary:")
    print(summary.to_string())
    return df


def standardize_gender(value: object) -> str:
    """Normalize free-text gender responses into Male, Female, or Other."""
    if pd.isna(value):
        return "Other"
    cleaned = str(value).strip().lower()
    if cleaned in MALE_TERMS:
        return "Male"
    if cleaned in FEMALE_TERMS:
        return "Female"
    return "Other"


def group_country(value: object) -> str:
    """Keep top survey countries explicitly and group sparse countries into Other."""
    if pd.isna(value):
        return "Other"
    country = str(value).strip()
    return country if country in TOP_COUNTRIES else "Other"


def clean_data(raw_df: pd.DataFrame) -> pd.DataFrame:
    """Clean raw OSMI 2014 survey responses.

    Steps:
    1. Drop Timestamp, comments, and sparse US-only state column.
    2. Remove exact duplicate rows after dropping Timestamp/comments.
    3. Filter Age outliers to realistic working ages [18, 70].
    4. Standardize Gender into Male / Female / Other.
    5. Group sparse Country entries into Other.
    6. Impute missing self_employed with mode and missing work_interfere with 'Unknown'.
    """
    df = raw_df.copy()
    cols_to_drop = [c for c in DROP_COLS if c in df.columns]
    df = df.drop(columns=cols_to_drop)
    df = df.drop_duplicates().reset_index(drop=True)

    df = df[(df["Age"] >= 18) & (df["Age"] <= 70)].copy()
    df["Age"] = df["Age"].astype(int)

    df["Gender"] = df["Gender"].apply(standardize_gender)
    df["Country"] = df["Country"].apply(group_country)

    self_emp_mode = df["self_employed"].mode(dropna=True)[0]
    df["self_employed"] = df["self_employed"].fillna(self_emp_mode)
    df["work_interfere"] = df["work_interfere"].fillna("Unknown")

    return df.reset_index(drop=True)


def compute_risk_score(df: pd.DataFrame) -> pd.DataFrame:
    """Derive 0-10 Mental Health Risk Score and 3-class Risk Level without leakage.

    Target formula uses only SCORE_BUILDING_COLS:
      risk_score = treatment (0/3.0)
                 + family_history (0/2.0)
                 + mental_health_consequence (0/1.0/2.0)
                 + obs_consequence (0/1.5)
                 + mental_vs_physical (0/0.75/1.5)
    """
    out = df.copy()
    score = pd.Series(0.0, index=out.index, dtype=float)
    for col, mapping in SCORE_WEIGHTS.items():
        mapped = out[col].map(mapping)
        if mapped.isnull().any():
            unexpected = out.loc[mapped.isnull(), col].unique().tolist()
            raise ValueError(f"Unexpected values in '{col}': {unexpected}")
        score = score + mapped

    out["risk_score"] = score.round(2)
    out["risk_level"] = pd.cut(
        out["risk_score"],
        bins=RISK_BINS,
        labels=RISK_LABELS,
    ).astype(str)
    return out


def validate_no_leakage(feature_cols: list[str]) -> None:
    """Ensure zero overlap between model input features and score-building columns."""
    overlap = set(feature_cols).intersection(SCORE_BUILDING_COLS)
    if overlap:
        raise RuntimeError(f"Target leakage detected in features: {sorted(overlap)}")


def run_preprocessing(
    raw_path: Path = DATA_RAW_PATH,
    processed_path: Path = DATA_PROCESSED_PATH,
) -> pd.DataFrame:
    """Execute full cleaning + target creation pipeline and save processed dataset."""
    raw_df = inspect_raw_data(raw_path)
    cleaned_df = clean_data(raw_df)
    scored_df = compute_risk_score(cleaned_df)
    validate_no_leakage(ALL_INPUT_FEATURES)

    processed_path.parent.mkdir(parents=True, exist_ok=True)
    scored_df.to_csv(processed_path, index=False)

    print(f"\nCleaned & scored shape: {scored_df.shape}")
    print("Gender distribution:", scored_df["Gender"].value_counts().to_dict())
    print("Risk level distribution:", scored_df["risk_level"].value_counts().to_dict())
    print(
        "Risk score summary:",
        scored_df["risk_score"].describe().round(3).to_dict(),
    )
    print(f"Saved processed dataset to: {processed_path}")
    return scored_df


if __name__ == "__main__":
    run_preprocessing()
