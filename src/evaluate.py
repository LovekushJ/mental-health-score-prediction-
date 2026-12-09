"""Model evaluation plots and diagnostic reports."""

from __future__ import annotations

import json
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.metrics import (
    auc,
    classification_report,
    confusion_matrix,
    roc_curve,
)
from sklearn.preprocessing import label_binarize

from src.config import FIGURES_DIR, METADATA_PATH, REPORTS_DIR, RISK_LABELS

sns.set_theme(style="whitegrid", context="notebook")


def plot_confusion_matrix(
    y_true: list[str],
    y_pred: list[str],
    best_cls_name: str,
    figures_dir: Path = FIGURES_DIR,
) -> Path:
    """Save normalized and raw-count confusion matrix for the best classifier."""
    cm = confusion_matrix(y_true, y_pred, labels=RISK_LABELS)
    cm_norm = cm.astype(float) / cm.sum(axis=1, keepdims=True)

    annot = np.empty_like(cm, dtype=object)
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            annot[i, j] = f"{cm[i, j]}\n({cm_norm[i, j]*100:.1f}%)"

    fig, ax = plt.subplots(figsize=(6.8, 5.5))
    sns.heatmap(
        cm_norm,
        annot=annot,
        fmt="",
        cmap="Blues",
        xticklabels=RISK_LABELS,
        yticklabels=RISK_LABELS,
        vmin=0,
        vmax=1,
        ax=ax,
    )
    ax.set_title(f"Confusion Matrix — {best_cls_name} (Test Set)")
    ax.set_xlabel("Predicted Risk Level")
    ax.set_ylabel("True Risk Level")
    fig.tight_layout()
    out_path = figures_dir / "confusion_matrix.png"
    fig.savefig(out_path, dpi=180, bbox_inches="tight")
    plt.close(fig)
    return out_path


def plot_roc_curves(
    y_true: list[str],
    y_proba: np.ndarray,
    best_cls_name: str,
    figures_dir: Path = FIGURES_DIR,
) -> Path:
    """Save One-vs-Rest ROC curves for Low, Medium, High classes."""
    y_bin = label_binarize(y_true, classes=RISK_LABELS)
    colors = {"Low": "#2b9348", "Medium": "#f77f00", "High": "#d62828"}

    fig, ax = plt.subplots(figsize=(7, 5.5))
    for idx, label in enumerate(RISK_LABELS):
        fpr, tpr, _ = roc_curve(y_bin[:, idx], y_proba[:, idx])
        roc_auc = auc(fpr, tpr)
        ax.plot(
            fpr,
            tpr,
            color=colors[label],
            linewidth=2.2,
            label=f"{label} vs Rest (AUC = {roc_auc:.3f})",
        )
    ax.plot([0, 1], [0, 1], "k--", alpha=0.5, label="Random Baseline")
    ax.set_title(f"One-vs-Rest ROC Curves — {best_cls_name}")
    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate")
    ax.legend(loc="lower right")
    fig.tight_layout()
    out_path = figures_dir / "roc_curves.png"
    fig.savefig(out_path, dpi=180, bbox_inches="tight")
    plt.close(fig)
    return out_path


def plot_model_comparison(
    cls_df: pd.DataFrame,
    reg_df: pd.DataFrame,
    figures_dir: Path = FIGURES_DIR,
) -> Path:
    """Save side-by-side comparison of classification and regression models."""
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 5))

    cls_melted = cls_df.melt(
        id_vars="model",
        value_vars=["test_accuracy", "test_f1_macro", "test_roc_auc_ovr"],
        var_name="Metric",
        value_name="Score",
    )
    cls_melted["Metric"] = cls_melted["Metric"].map(
        {
            "test_accuracy": "Accuracy",
            "test_f1_macro": "Macro F1",
            "test_roc_auc_ovr": "ROC-AUC (OvR)",
        }
    )
    sns.barplot(data=cls_melted, y="model", x="Score", hue="Metric", ax=axes[0])
    axes[0].set_title("Classification Models (Test Set)")
    axes[0].set_xlim(0, 1.0)
    axes[0].set_ylabel("")
    axes[0].legend(loc="lower right")

    reg_sorted = reg_df.sort_values("test_rmse", ascending=True)
    x = np.arange(len(reg_sorted))
    width = 0.36
    axes[1].bar(x - width / 2, reg_sorted["test_rmse"], width, label="RMSE (lower=better)", color="#457b9d")
    axes[1].bar(x + width / 2, reg_sorted["test_mae"], width, label="MAE (lower=better)", color="#2a9d8f")
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(reg_sorted["model"], rotation=15, ha="right")
    axes[1].set_ylabel("Error (0-10 Score Scale)")
    axes[1].set_title("Regression Models (Test Set Error & R2)")
    for i, (_, row) in enumerate(reg_sorted.iterrows()):
        axes[1].text(
            i,
            max(row["test_rmse"], row["test_mae"]) + 0.05,
            f"R2={row['test_r2']:.3f}",
            ha="center",
            fontsize=9,
            fontweight="bold",
        )
    axes[1].set_ylim(0, max(reg_sorted["test_rmse"].max(), 2.2) * 1.15)
    axes[1].legend()

    fig.tight_layout()
    out_path = figures_dir / "model_comparison.png"
    fig.savefig(out_path, dpi=180, bbox_inches="tight")
    plt.close(fig)
    return out_path


def plot_regression_diagnostics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    best_reg_name: str,
    figures_dir: Path = FIGURES_DIR,
) -> Path:
    """Save predicted vs actual scatter plot and residuals histogram."""
    residuals = y_true - y_pred
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8))

    axes[0].scatter(y_true, y_pred, alpha=0.55, color="#1d3557", edgecolor="white")
    axes[0].plot([0, 10], [0, 10], "r--", linewidth=1.5, label="Ideal (y = x)")
    axes[0].set_title(f"Predicted vs Actual Risk Score — {best_reg_name}")
    axes[0].set_xlabel("True Risk Score (0-10)")
    axes[0].set_ylabel("Predicted Risk Score (0-10)")
    axes[0].set_xlim(-0.3, 10.3)
    axes[0].set_ylim(-0.3, 10.3)
    axes[0].legend()

    sns.histplot(residuals, bins=18, kde=True, color="#e76f51", ax=axes[1])
    axes[1].axvline(0, color="black", linestyle="--", linewidth=1.2)
    axes[1].set_title("Residuals Distribution (True - Predicted)")
    axes[1].set_xlabel("Residual")
    axes[1].set_ylabel("Count")

    fig.tight_layout()
    out_path = figures_dir / "regression_diagnostics.png"
    fig.savefig(out_path, dpi=180, bbox_inches="tight")
    plt.close(fig)
    return out_path


def generate_evaluation_reports(
    reports_dir: Path = REPORTS_DIR,
    figures_dir: Path = FIGURES_DIR,
    metadata_path: Path = METADATA_PATH,
) -> None:
    """Load saved test predictions and produce evaluation figures and text report."""
    figures_dir.mkdir(parents=True, exist_ok=True)
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    bundle = json.loads((reports_dir / "test_predictions.json").read_text(encoding="utf-8"))
    cls_df = pd.read_csv(reports_dir / "model_comparison_cls.csv")
    reg_df = pd.read_csv(reports_dir / "model_comparison_reg.csv")

    y_cls_test = bundle["y_cls_test"]
    y_cls_pred = bundle["y_cls_pred"]
    y_cls_proba = np.array(bundle["y_cls_proba"])
    y_reg_test = np.array(bundle["y_reg_test"])
    y_reg_pred = np.array(bundle["y_reg_pred"])

    plot_confusion_matrix(y_cls_test, y_cls_pred, metadata["best_classifier"], figures_dir)
    plot_roc_curves(y_cls_test, y_cls_proba, metadata["best_classifier"], figures_dir)
    plot_model_comparison(cls_df, reg_df, figures_dir)
    plot_regression_diagnostics(y_reg_test, y_reg_pred, metadata["best_regressor"], figures_dir)

    report_txt = classification_report(y_cls_test, y_cls_pred, labels=RISK_LABELS, digits=4)
    (reports_dir / "classification_report.txt").write_text(report_txt, encoding="utf-8")
    print("\nTest Set Classification Report:\n")
    print(report_txt)


if __name__ == "__main__":
    generate_evaluation_reports()
