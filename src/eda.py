"""Exploratory Data Analysis (EDA) plotting utilities."""

from __future__ import annotations

from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns

from src.config import (
    DATA_PROCESSED_PATH,
    FIGURES_DIR,
    ORDINAL_CATEGORY_ORDER,
    RISK_LABELS,
)

sns.set_theme(style="whitegrid", context="notebook", palette="muted")


def plot_target_distribution(df: pd.DataFrame, figures_dir: Path = FIGURES_DIR) -> Path:
    """Save distribution of 0-10 Mental Health Risk Score and 3-class Risk Level."""
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8))

    sns.histplot(
        df["risk_score"],
        bins=15,
        kde=True,
        color="#2a6f97",
        ax=axes[0],
    )
    axes[0].axvline(3.25, color="#2b9348", linestyle="--", linewidth=1.5, label="Low/Med (3.25)")
    axes[0].axvline(6.25, color="#d62828", linestyle="--", linewidth=1.5, label="Med/High (6.25)")
    axes[0].set_title("Mental Health Risk Score Distribution (0-10)")
    axes[0].set_xlabel("Risk Score")
    axes[0].set_ylabel("Respondents")
    axes[0].legend()

    counts = df["risk_level"].value_counts().reindex(RISK_LABELS)
    palette = {"Low": "#2b9348", "Medium": "#f77f00", "High": "#d62828"}
    bars = axes[1].bar(
        counts.index,
        counts.values,
        color=[palette[lbl] for lbl in counts.index],
        edgecolor="black",
        alpha=0.9,
    )
    for bar, val in zip(bars, counts.values):
        pct = 100.0 * val / len(df)
        axes[1].text(
            bar.get_x() + bar.get_width() / 2,
            val + 8,
            f"{val}\n({pct:.1f}%)",
            ha="center",
            va="bottom",
            fontsize=10,
            fontweight="bold",
        )
    axes[1].set_title("Derived Risk Level Distribution (Low / Medium / High)")
    axes[1].set_xlabel("Risk Level")
    axes[1].set_ylabel("Respondents")
    axes[1].set_ylim(0, max(counts.values) * 1.18)

    fig.tight_layout()
    out_path = figures_dir / "target_distribution.png"
    fig.savefig(out_path, dpi=180, bbox_inches="tight")
    plt.close(fig)
    return out_path


def plot_treatment_vs_family_history(
    df: pd.DataFrame, figures_dir: Path = FIGURES_DIR
) -> Path:
    """Save stacked/grouped bar chart of treatment status vs family history."""
    fig, ax = plt.subplots(figsize=(7.5, 5))
    ct = pd.crosstab(df["family_history"], df["treatment"])
    ct_pct = pd.crosstab(df["family_history"], df["treatment"], normalize="index") * 100

    ct.plot(
        kind="bar",
        ax=ax,
        color=["#6c757d", "#1d3557"],
        edgecolor="black",
        width=0.6,
    )
    for container, col in zip(ax.containers, ct.columns):
        for idx, bar in enumerate(container):
            val = bar.get_height()
            pct = ct_pct.iloc[idx][col]
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                val + 6,
                f"{int(val)} ({pct:.1f}%)",
                ha="center",
                va="bottom",
                fontsize=9,
            )

    ax.set_title("Mental Health Treatment by Family History")
    ax.set_xlabel("Family History of Mental Illness")
    ax.set_ylabel("Respondents")
    ax.set_xticklabels(ax.get_xticklabels(), rotation=0)
    ax.set_ylim(0, ct.values.max() * 1.15)
    ax.legend(title="Sought Treatment")

    fig.tight_layout()
    out_path = figures_dir / "treatment_vs_family_history.png"
    fig.savefig(out_path, dpi=180, bbox_inches="tight")
    plt.close(fig)
    return out_path


def plot_work_interfere(df: pd.DataFrame, figures_dir: Path = FIGURES_DIR) -> Path:
    """Save work interference distribution segmented by risk level."""
    order = ORDINAL_CATEGORY_ORDER["work_interfere"]
    fig, ax = plt.subplots(figsize=(8.5, 5))
    sns.countplot(
        data=df,
        x="work_interfere",
        order=order,
        hue="risk_level",
        hue_order=RISK_LABELS,
        palette={"Low": "#2b9348", "Medium": "#f77f00", "High": "#d62828"},
        ax=ax,
    )
    ax.set_title("Work Interference Frequency by Mental Health Risk Level")
    ax.set_xlabel("Mental Health Interferes with Work")
    ax.set_ylabel("Respondents")
    ax.legend(title="Risk Level")

    fig.tight_layout()
    out_path = figures_dir / "work_interfere.png"
    fig.savefig(out_path, dpi=180, bbox_inches="tight")
    plt.close(fig)
    return out_path


def plot_company_size(df: pd.DataFrame, figures_dir: Path = FIGURES_DIR) -> Path:
    """Save company size distribution and mean risk score by company size."""
    order = ORDINAL_CATEGORY_ORDER["no_employees"]
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.8))

    sns.countplot(
        data=df,
        x="no_employees",
        order=order,
        color="#457b9d",
        ax=axes[0],
    )
    axes[0].set_title("Respondent Count by Company Size")
    axes[0].set_xlabel("Number of Employees")
    axes[0].set_ylabel("Respondents")
    axes[0].tick_params(axis="x", rotation=25)

    means = df.groupby("no_employees")["risk_score"].mean().reindex(order)
    sns.barplot(
        x=means.index,
        y=means.values,
        color="#e76f51",
        ax=axes[1],
    )
    for i, val in enumerate(means.values):
        axes[1].text(i, val + 0.08, f"{val:.2f}", ha="center", va="bottom", fontsize=9)
    axes[1].set_title("Mean Mental Health Risk Score by Company Size")
    axes[1].set_xlabel("Number of Employees")
    axes[1].set_ylabel("Mean Risk Score (0-10)")
    axes[1].set_ylim(0, max(means.values) * 1.18)
    axes[1].tick_params(axis="x", rotation=25)

    fig.tight_layout()
    out_path = figures_dir / "company_size.png"
    fig.savefig(out_path, dpi=180, bbox_inches="tight")
    plt.close(fig)
    return out_path


def plot_correlation_heatmap(
    df: pd.DataFrame, figures_dir: Path = FIGURES_DIR
) -> Path:
    """Save Pearson correlation heatmap across ordinal/numeric features and risk_score."""
    enc = pd.DataFrame(index=df.index)
    enc["Age"] = df["Age"]
    for col, order in ORDINAL_CATEGORY_ORDER.items():
        mapping = {cat: idx for idx, cat in enumerate(order)}
        enc[col] = df[col].map(mapping)
    enc["remote_work"] = df["remote_work"].map({"No": 0, "Yes": 1})
    enc["tech_company"] = df["tech_company"].map({"No": 0, "Yes": 1})
    enc["self_employed"] = df["self_employed"].map({"No": 0, "Yes": 1})
    enc["risk_score"] = df["risk_score"]

    corr = enc.corr()
    fig, ax = plt.subplots(figsize=(13, 10))
    sns.heatmap(
        corr,
        annot=True,
        fmt=".2f",
        cmap="RdBu_r",
        center=0,
        vmin=-0.7,
        vmax=0.7,
        square=True,
        linewidths=0.4,
        annot_kws={"size": 7.5},
        ax=ax,
    )
    ax.set_title("Correlation Heatmap: Ordinal/Binary Features vs Mental Health Risk Score")
    fig.tight_layout()
    out_path = figures_dir / "correlation_heatmap.png"
    fig.savefig(out_path, dpi=180, bbox_inches="tight")
    plt.close(fig)
    return out_path


def generate_all_eda_figures(
    processed_path: Path = DATA_PROCESSED_PATH,
    figures_dir: Path = FIGURES_DIR,
) -> list[Path]:
    """Generate and save all required EDA plots."""
    figures_dir.mkdir(parents=True, exist_ok=True)
    df = pd.read_csv(processed_path)
    paths = [
        plot_target_distribution(df, figures_dir),
        plot_treatment_vs_family_history(df, figures_dir),
        plot_work_interfere(df, figures_dir),
        plot_company_size(df, figures_dir),
        plot_correlation_heatmap(df, figures_dir),
    ]
    for path in paths:
        print(f"Saved EDA figure: {path}")
    return paths


if __name__ == "__main__":
    generate_all_eda_figures()
