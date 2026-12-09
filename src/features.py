"""Preprocessing ColumnTransformer and multi-method feature selection."""

from __future__ import annotations

from functools import partial
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.feature_selection import (
    SelectKBest,
    mutual_info_classif,
    mutual_info_regression,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder, StandardScaler

from src.config import (
    ALL_INPUT_FEATURES,
    DATA_PROCESSED_PATH,
    FIGURES_DIR,
    NOMINAL_FEATURES,
    NUMERIC_FEATURES,
    ORDINAL_CATEGORY_ORDER,
    ORDINAL_FEATURES,
    RANDOM_STATE,
    REPORTS_DIR,
    TEST_SIZE,
)


def build_preprocessor(feature_cols: list[str] | None = None) -> ColumnTransformer:
    """Create a ColumnTransformer with explicit OrdinalEncoder, OneHotEncoder, and StandardScaler."""
    cols = list(feature_cols) if feature_cols is not None else list(ALL_INPUT_FEATURES)

    num_cols = [c for c in cols if c in NUMERIC_FEATURES]
    ord_cols = [c for c in cols if c in ORDINAL_FEATURES]
    nom_cols = [c for c in cols if c in NOMINAL_FEATURES]

    transformers: list[tuple[str, object, list[str]]] = []

    if num_cols:
        transformers.append(("num", StandardScaler(), num_cols))

    if ord_cols:
        ord_categories = [ORDINAL_CATEGORY_ORDER[c] for c in ord_cols]
        ord_pipe = Pipeline(
            steps=[
                (
                    "ordinal",
                    OrdinalEncoder(
                        categories=ord_categories,
                        handle_unknown="use_encoded_value",
                        unknown_value=-1,
                    ),
                ),
                ("scaler", StandardScaler()),
            ]
        )
        transformers.append(("ord", ord_pipe, ord_cols))

    if nom_cols:
        transformers.append(
            (
                "nom",
                OneHotEncoder(handle_unknown="ignore", sparse_output=False),
                nom_cols,
            )
        )

    return ColumnTransformer(transformers=transformers, remainder="drop")


def _map_transformed_to_original(
    feature_names: list[str], candidate_cols: list[str]
) -> list[str]:
    """Map transformed ColumnTransformer feature names back to original column names."""
    mapped: list[str] = []
    # Sort longest first so prefix matching never confuses similar names
    sorted_candidates = sorted(candidate_cols, key=len, reverse=True)
    for name in feature_names:
        raw = name.split("__", 1)[-1]
        matched = raw
        for col in sorted_candidates:
            if raw == col or raw.startswith(f"{col}_"):
                matched = col
                break
        mapped.append(matched)
    return mapped


def run_feature_selection(
    X_train: pd.DataFrame,
    y_cls_train: pd.Series,
    y_reg_train: pd.Series,
    reports_dir: Path = REPORTS_DIR,
    figures_dir: Path = FIGURES_DIR,
    min_combined_rank_keep: int = 16,
) -> tuple[list[str], pd.DataFrame]:
    """Evaluate features via correlation filter, SelectKBest (MI), and RandomForest importance.

    All computations are fit strictly on X_train to prevent data leakage.
    """
    reports_dir.mkdir(parents=True, exist_ok=True)
    figures_dir.mkdir(parents=True, exist_ok=True)

    candidate_cols = list(X_train.columns)
    preprocessor = build_preprocessor(candidate_cols)
    X_trans = preprocessor.fit_transform(X_train)
    trans_names = list(preprocessor.get_feature_names_out())
    orig_mapping = _map_transformed_to_original(trans_names, candidate_cols)

    X_df = pd.DataFrame(X_trans, columns=trans_names)

    # 1. Correlation filter: check max inter-feature correlation across different original columns
    corr_matrix = X_df.corr().abs().fillna(0.0)
    max_cross_corr: dict[str, float] = {col: 0.0 for col in candidate_cols}
    for i in range(len(trans_names)):
        for j in range(i + 1, len(trans_names)):
            if orig_mapping[i] != orig_mapping[j]:
                val = float(corr_matrix.iloc[i, j])
                max_cross_corr[orig_mapping[i]] = max(max_cross_corr[orig_mapping[i]], val)
                max_cross_corr[orig_mapping[j]] = max(max_cross_corr[orig_mapping[j]], val)

    target_corr = X_df.apply(lambda s: abs(float(np.corrcoef(s, y_reg_train)[0, 1]))).fillna(0.0)

    # 2. SelectKBest using mutual information (classification & regression)
    mi_cls_fn = partial(mutual_info_classif, random_state=RANDOM_STATE)
    mi_reg_fn = partial(mutual_info_regression, random_state=RANDOM_STATE)

    skb_cls = SelectKBest(score_func=mi_cls_fn, k="all").fit(X_trans, y_cls_train)
    skb_reg = SelectKBest(score_func=mi_reg_fn, k="all").fit(X_trans, y_reg_train)

    # 3. RandomForest feature importance (classification & regression)
    rf_cls = RandomForestClassifier(
        n_estimators=300, random_state=RANDOM_STATE, n_jobs=-1
    ).fit(X_trans, y_cls_train)
    rf_reg = RandomForestRegressor(
        n_estimators=300, random_state=RANDOM_STATE, n_jobs=-1
    ).fit(X_trans, y_reg_train)

    per_trans_df = pd.DataFrame(
        {
            "transformed_feature": trans_names,
            "original_feature": orig_mapping,
            "abs_target_corr": target_corr.values,
            "mi_classif": skb_cls.scores_,
            "mi_regress": skb_reg.scores_,
            "rf_cls_importance": rf_cls.feature_importances_,
            "rf_reg_importance": rf_reg.feature_importances_,
        }
    )

    agg = (
        per_trans_df.groupby("original_feature", as_index=False)
        .agg(
            max_abs_target_corr=("abs_target_corr", "max"),
            mi_classif=("mi_classif", "sum"),
            mi_regress=("mi_regress", "sum"),
            rf_cls_importance=("rf_cls_importance", "sum"),
            rf_reg_importance=("rf_reg_importance", "sum"),
        )
    )
    agg["max_collinear_r"] = agg["original_feature"].map(max_cross_corr)

    # Normalized composite score across correlation, MI, and RF importance
    for metric in ["max_abs_target_corr", "mi_classif", "mi_regress", "rf_cls_importance", "rf_reg_importance"]:
        denom = agg[metric].max()
        agg[f"{metric}_norm"] = agg[metric] / denom if denom > 0 else 0.0

    agg["composite_score"] = (
        0.20 * agg["max_abs_target_corr_norm"]
        + 0.20 * agg["mi_classif_norm"]
        + 0.20 * agg["mi_regress_norm"]
        + 0.20 * agg["rf_cls_importance_norm"]
        + 0.20 * agg["rf_reg_importance_norm"]
    )
    agg = agg.sort_values("composite_score", ascending=False).reset_index(drop=True)

    # Keep features with no extreme collinearity (r < 0.85) and top composite signal
    agg["kept"] = False
    eligible = agg[agg["max_collinear_r"] < 0.85].head(min_combined_rank_keep).index
    agg.loc[eligible, "kept"] = True
    agg["reason"] = np.where(
        agg["kept"],
        "Retained (strong MI / RF importance / target correlation; non-collinear)",
        np.where(
            agg["max_collinear_r"] >= 0.85,
            "Dropped (high collinearity r >= 0.85)",
            "Dropped (lowest composite MI & RF importance)",
        ),
    )

    summary_cols = [
        "original_feature",
        "max_abs_target_corr",
        "mi_classif",
        "mi_regress",
        "rf_cls_importance",
        "rf_reg_importance",
        "max_collinear_r",
        "composite_score",
        "kept",
        "reason",
    ]
    summary = agg[summary_cols].copy()
    summary.to_csv(reports_dir / "feature_selection.csv", index=False)

    # Save visual summary plot
    fig, axes = plt.subplots(1, 2, figsize=(13, 6))
    ordered = summary.sort_values("composite_score", ascending=True)
    colors = ["#2a6f97" if k else "#adb5bd" for k in ordered["kept"]]

    axes[0].barh(ordered["original_feature"], ordered["rf_cls_importance"], color=colors)
    axes[0].set_title("Random Forest Feature Importance (Aggregated)")
    axes[0].set_xlabel("Importance")

    axes[1].barh(ordered["original_feature"], ordered["composite_score"], color=colors)
    axes[1].set_title("Composite Selection Score (Corr + MI + RF)\nBlue = Kept, Grey = Dropped")
    axes[1].set_xlabel("Normalized Composite Score")

    fig.tight_layout()
    fig.savefig(figures_dir / "feature_selection.png", dpi=180, bbox_inches="tight")
    plt.close(fig)

    kept_features = summary.loc[summary["kept"], "original_feature"].tolist()
    # Preserve canonical column order from ALL_INPUT_FEATURES
    kept_ordered = [c for c in ALL_INPUT_FEATURES if c in kept_features]
    return kept_ordered, summary


if __name__ == "__main__":
    df = pd.read_csv(DATA_PROCESSED_PATH)
    X = df[ALL_INPUT_FEATURES]
    y_cls = df["risk_level"]
    y_reg = df["risk_score"]
    X_tr, _, y_cls_tr, _, y_reg_tr, _ = train_test_split(
        X, y_cls, y_reg, test_size=TEST_SIZE, stratify=y_cls, random_state=RANDOM_STATE
    )
    kept, table = run_feature_selection(X_tr, y_cls_tr, y_reg_tr)
    print(table.to_string(index=False))
    print("\nKept features:", kept)
