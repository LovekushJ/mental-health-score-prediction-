"""Model training, hyperparameter tuning (5-fold CV), leakage check, and model selection."""

from __future__ import annotations

import json
from pathlib import Path
import warnings
import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import (
    GradientBoostingClassifier,
    GradientBoostingRegressor,
    RandomForestClassifier,
    RandomForestRegressor,
)
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    mean_absolute_error,
    precision_score,
    r2_score,
    recall_score,
    roc_auc_score,
    root_mean_squared_error,
)
from sklearn.model_selection import GridSearchCV, KFold, StratifiedKFold, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier

from src.config import (
    ALL_INPUT_FEATURES,
    CLASSIFIER_PATH,
    DATA_PROCESSED_PATH,
    FIGURES_DIR,
    METADATA_PATH,
    MODELS_DIR,
    NOMINAL_FEATURES,
    NUMERIC_FEATURES,
    ORDINAL_CATEGORY_ORDER,
    ORDINAL_FEATURES,
    RANDOM_STATE,
    REGRESSOR_PATH,
    REPORTS_DIR,
    RISK_LABELS,
    SCORE_BUILDING_COLS,
    SCORE_WEIGHTS,
    TEST_SIZE,
    TOP_COUNTRIES,
)
from src.features import build_preprocessor, run_feature_selection
from src.preprocess import validate_no_leakage


def _build_classification_specs() -> dict[str, tuple[object, dict[str, list[object]]]]:
    """Return candidate classifiers and their GridSearchCV parameter grids."""
    return {
        "Logistic Regression": (
            LogisticRegression(max_iter=2000, random_state=RANDOM_STATE),
            {
                "model__C": [0.05, 0.1, 0.5, 1.0, 5.0],
                "model__class_weight": [None, "balanced"],
            },
        ),
        "Decision Tree": (
            DecisionTreeClassifier(random_state=RANDOM_STATE),
            {
                "model__max_depth": [3, 4, 5, 7, 10],
                "model__min_samples_leaf": [5, 10, 20],
                "model__criterion": ["gini", "entropy"],
            },
        ),
        "Random Forest": (
            RandomForestClassifier(random_state=RANDOM_STATE),
            {
                "model__n_estimators": [150, 250],
                "model__max_depth": [6, 10, 14, None],
                "model__min_samples_leaf": [2, 5, 10],
            },
        ),
        "Gradient Boosting": (
            GradientBoostingClassifier(random_state=RANDOM_STATE),
            {
                "model__n_estimators": [100, 160],
                "model__learning_rate": [0.03, 0.06, 0.1],
                "model__max_depth": [2, 3],
                "model__subsample": [0.8, 1.0],
            },
        ),
        "SVM (RBF/Linear)": (
            SVC(probability=True, random_state=RANDOM_STATE),
            {
                "model__C": [0.25, 0.5, 1.0, 3.0],
                "model__kernel": ["rbf", "linear"],
                "model__gamma": ["scale", "auto"],
            },
        ),
    }


def _build_regression_specs() -> dict[str, tuple[object, dict[str, list[object]]]]:
    """Return candidate regressors and their GridSearchCV parameter grids."""
    return {
        "Linear Regression": (
            LinearRegression(),
            {"model__fit_intercept": [True, False]},
        ),
        "Random Forest Regressor": (
            RandomForestRegressor(random_state=RANDOM_STATE),
            {
                "model__n_estimators": [150, 250],
                "model__max_depth": [6, 10, 14, None],
                "model__min_samples_leaf": [3, 6, 12],
            },
        ),
        "Gradient Boosting Regressor": (
            GradientBoostingRegressor(random_state=RANDOM_STATE),
            {
                "model__n_estimators": [100, 160],
                "model__learning_rate": [0.03, 0.06, 0.1],
                "model__max_depth": [2, 3],
                "model__subsample": [0.8, 1.0],
            },
        ),
    }


def train_and_evaluate(
    processed_path: Path = DATA_PROCESSED_PATH,
    models_dir: Path = MODELS_DIR,
    reports_dir: Path = REPORTS_DIR,
    figures_dir: Path = FIGURES_DIR,
) -> dict[str, object]:
    """Train, tune, compare, and persist classification and regression models."""
    models_dir.mkdir(parents=True, exist_ok=True)
    reports_dir.mkdir(parents=True, exist_ok=True)
    figures_dir.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(processed_path)
    validate_no_leakage(ALL_INPUT_FEATURES)

    X = df[ALL_INPUT_FEATURES].copy()
    y_cls = df["risk_level"].copy()
    y_reg = df["risk_score"].copy()

    # Stratified 80/20 split shared identically across classification and regression
    (
        X_train_full,
        X_test_full,
        y_cls_train,
        y_cls_test,
        y_reg_train,
        y_reg_test,
    ) = train_test_split(
        X,
        y_cls,
        y_reg,
        test_size=TEST_SIZE,
        stratify=y_cls,
        random_state=RANDOM_STATE,
    )

    # Multi-method feature selection strictly on training split
    kept_features, fs_summary = run_feature_selection(
        X_train_full,
        y_cls_train,
        y_reg_train,
        reports_dir=reports_dir,
        figures_dir=figures_dir,
        min_combined_rank_keep=16,
    )
    validate_no_leakage(kept_features)

    X_train = X_train_full[kept_features].copy()
    X_test = X_test_full[kept_features].copy()

    print(f"\nTrain shape: {X_train.shape} | Test shape: {X_test.shape}")
    print(f"Kept {len(kept_features)}/{len(ALL_INPUT_FEATURES)} features: {kept_features}")

    # ------------------------------------------------------------------
    # Classification training & 5-fold GridSearchCV
    # ------------------------------------------------------------------
    warnings.filterwarnings("ignore", category=FutureWarning)
    cv_cls = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    cls_results: list[dict[str, object]] = []
    cls_pipelines: dict[str, Pipeline] = {}

    for name, (estimator, param_grid) in _build_classification_specs().items():
        pipe = Pipeline(
            steps=[
                ("preprocessor", build_preprocessor(kept_features)),
                ("model", estimator),
            ]
        )
        grid = GridSearchCV(
            estimator=pipe,
            param_grid=param_grid,
            cv=cv_cls,
            scoring="f1_macro",
            n_jobs=1,
            refit=True,
        )
        grid.fit(X_train, y_cls_train)
        best_pipe: Pipeline = grid.best_estimator_
        cls_pipelines[name] = best_pipe

        y_pred = best_pipe.predict(X_test)
        y_proba = best_pipe.predict_proba(X_test)
        model_classes = list(best_pipe.classes_)

        # Reorder probability columns to canonical RISK_LABELS for consistent OvR ROC-AUC
        label_indices = [model_classes.index(lbl) for lbl in RISK_LABELS]
        y_proba_ordered = y_proba[:, label_indices]

        acc = float(accuracy_score(y_cls_test, y_pred))
        prec = float(precision_score(y_cls_test, y_pred, average="macro", zero_division=0))
        rec = float(recall_score(y_cls_test, y_pred, average="macro", zero_division=0))
        f1 = float(f1_score(y_cls_test, y_pred, average="macro", zero_division=0))
        roc_auc = float(
            roc_auc_score(
                y_cls_test,
                y_proba,
                labels=model_classes,
                multi_class="ovr",
                average="macro",
            )
        )
        cm = confusion_matrix(y_cls_test, y_pred, labels=RISK_LABELS).tolist()

        # Leakage sanity check
        if acc >= 0.98:
            raise RuntimeError(
                f"Suspicious near-100% classification accuracy ({acc:.4f}) for {name}; investigate leakage!"
            )

        cls_results.append(
            {
                "model": name,
                "cv_f1_macro": round(float(grid.best_score_), 4),
                "test_accuracy": round(acc, 4),
                "test_precision_macro": round(prec, 4),
                "test_recall_macro": round(rec, 4),
                "test_f1_macro": round(f1, 4),
                "test_roc_auc_ovr": round(roc_auc, 4),
                "best_params": json.dumps(grid.best_params_),
                "confusion_matrix": json.dumps(cm),
            }
        )
        print(
            f"[CLS] {name:22s} | CV F1={grid.best_score_:.4f} | "
            f"Test Acc={acc:.4f} | Macro F1={f1:.4f} | ROC-AUC={roc_auc:.4f}"
        )

    cls_df = pd.DataFrame(cls_results).sort_values(
        by=["test_f1_macro", "test_roc_auc_ovr"], ascending=False
    ).reset_index(drop=True)
    cls_df.to_csv(reports_dir / "model_comparison_cls.csv", index=False)

    best_cls_name = str(cls_df.loc[0, "model"])
    best_cls_pipe = cls_pipelines[best_cls_name]

    # ------------------------------------------------------------------
    # Regression training & 5-fold GridSearchCV
    # ------------------------------------------------------------------
    cv_reg = KFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    reg_results: list[dict[str, object]] = []
    reg_pipelines: dict[str, Pipeline] = {}

    for name, (estimator, param_grid) in _build_regression_specs().items():
        pipe = Pipeline(
            steps=[
                ("preprocessor", build_preprocessor(kept_features)),
                ("model", estimator),
            ]
        )
        grid = GridSearchCV(
            estimator=pipe,
            param_grid=param_grid,
            cv=cv_reg,
            scoring="neg_root_mean_squared_error",
            n_jobs=1,
            refit=True,
        )
        grid.fit(X_train, y_reg_train)
        best_pipe = grid.best_estimator_
        reg_pipelines[name] = best_pipe

        y_pred_reg = np.clip(best_pipe.predict(X_test), 0.0, 10.0)
        mae = float(mean_absolute_error(y_reg_test, y_pred_reg))
        rmse = float(root_mean_squared_error(y_reg_test, y_pred_reg))
        r2 = float(r2_score(y_reg_test, y_pred_reg))

        if r2 >= 0.98:
            raise RuntimeError(
                f"Suspicious near-1.00 R2 ({r2:.4f}) for {name}; investigate leakage!"
            )

        reg_results.append(
            {
                "model": name,
                "cv_rmse": round(float(-grid.best_score_), 4),
                "test_mae": round(mae, 4),
                "test_rmse": round(rmse, 4),
                "test_r2": round(r2, 4),
                "best_params": json.dumps(grid.best_params_),
            }
        )
        print(
            f"[REG] {name:28s} | CV RMSE={-grid.best_score_:.4f} | "
            f"Test MAE={mae:.4f} | Test RMSE={rmse:.4f} | R2={r2:.4f}"
        )

    reg_df = pd.DataFrame(reg_results).sort_values(
        by=["test_rmse", "test_r2"], ascending=[True, False]
    ).reset_index(drop=True)
    reg_df.to_csv(reports_dir / "model_comparison_reg.csv", index=False)

    best_reg_name = str(reg_df.loc[0, "model"])
    best_reg_pipe = reg_pipelines[best_reg_name]

    # Persist compressed pipelines and check sizes (< 50 MB for Vercel)
    joblib.dump(best_cls_pipe, CLASSIFIER_PATH, compress=3)
    joblib.dump(best_reg_pipe, REGRESSOR_PATH, compress=3)

    cls_size_mb = CLASSIFIER_PATH.stat().st_size / (1024 * 1024)
    reg_size_mb = REGRESSOR_PATH.stat().st_size / (1024 * 1024)
    if cls_size_mb >= 50.0 or reg_size_mb >= 50.0:
        raise RuntimeError(
            f"Model exceeds 50 MB Vercel budget: cls={cls_size_mb:.2f}MB, reg={reg_size_mb:.2f}MB"
        )

    # Save metadata for inference, evaluation, and UI
    metadata = {
        "dataset": "OSMI Mental Health in Tech Survey (2014)",
        "rows_raw": 1259,
        "rows_cleaned": int(len(df)),
        "train_rows": int(len(X_train)),
        "test_rows": int(len(X_test)),
        "random_state": RANDOM_STATE,
        "score_building_columns": SCORE_BUILDING_COLS,
        "score_weights": SCORE_WEIGHTS,
        "risk_labels": RISK_LABELS,
        "kept_features": kept_features,
        "dropped_features": [c for c in ALL_INPUT_FEATURES if c not in kept_features],
        "feature_categories": {
            col: ORDINAL_CATEGORY_ORDER[col]
            for col in kept_features
            if col in ORDINAL_FEATURES
        },
        "nominal_options": {
            "Gender": ["Male", "Female", "Other"],
            "Country": TOP_COUNTRIES + ["Other"],
            "tech_company": ["Yes", "No"],
            "remote_work": ["Yes", "No"],
            "self_employed": ["No", "Yes"],
        },
        "numeric_bounds": {"Age": {"min": 18, "max": 70, "default": 31}},
        "best_classifier": best_cls_name,
        "best_regressor": best_reg_name,
        "best_classifier_metrics": cls_df.iloc[0].to_dict(),
        "best_regressor_metrics": reg_df.iloc[0].to_dict(),
        "artifact_sizes_mb": {
            "classifier_pipeline": round(cls_size_mb, 4),
            "regressor_pipeline": round(reg_size_mb, 4),
        },
    }
    METADATA_PATH.write_text(json.dumps(metadata, indent=2), encoding="utf-8")

    # Save evaluation bundle for evaluate.py
    eval_bundle = {
        "y_cls_test": y_cls_test.tolist(),
        "y_cls_pred": best_cls_pipe.predict(X_test).tolist(),
        "y_cls_proba": best_cls_pipe.predict_proba(X_test)[
            :, [list(best_cls_pipe.classes_).index(lbl) for lbl in RISK_LABELS]
        ].tolist(),
        "y_reg_test": y_reg_test.tolist(),
        "y_reg_pred": np.clip(best_reg_pipe.predict(X_test), 0.0, 10.0).tolist(),
    }
    (reports_dir / "test_predictions.json").write_text(
        json.dumps(eval_bundle, indent=2), encoding="utf-8"
    )

    print(f"\nBest Classifier: {best_cls_name} ({cls_size_mb:.3f} MB)")
    print(f"Best Regressor:  {best_reg_name} ({reg_size_mb:.3f} MB)")
    return metadata


if __name__ == "__main__":
    train_and_evaluate()
