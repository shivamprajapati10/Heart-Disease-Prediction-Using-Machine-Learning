"""Comprehensive Exploratory Data Analysis (EDA) pipeline."""

import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

from src.config import (
    CATEGORICAL_FEATURES,
    EDA_DIR,
    NUMERIC_FEATURES,
    TARGET,
    ensure_directories,
)
from src.preprocessing.pipeline import load_and_validate_dataset
from src.utils.logger import get_logger

logger = get_logger(__name__)
sns.set_theme(style="whitegrid")


def main() -> None:
    """Run full EDA and export CSV reports, JSON summary, and high-res figures."""
    ensure_directories()
    df, _, _ = load_and_validate_dataset()

    # 1. Missing values & duplicates
    missing_df = pd.DataFrame(
        {
            "Missing_Count": df.isnull().sum(),
            "Missing_Percentage": (df.isnull().mean() * 100).round(4),
        }
    )
    missing_df.to_csv(EDA_DIR / "missing_values.csv")

    duplicate_count = int(df.duplicated().sum())
    total_missing = int(df.isnull().sum().sum())

    # 2. Statistical summary
    stats_df = df.describe().T
    stats_df.to_csv(EDA_DIR / "statistical_summary.csv")

    # 3. Target distribution & class imbalance
    target_counts = df[TARGET].value_counts().sort_index()
    target_pct = (df[TARGET].value_counts(normalize=True).sort_index() * 100).round(2)
    minority_count = int(target_counts.min())
    majority_count = int(target_counts.max())
    imbalance_ratio = round(majority_count / max(minority_count, 1), 2)

    plt.figure(figsize=(7, 5))
    ax = sns.countplot(data=df, x=TARGET, hue=TARGET, palette=["#2E86AB", "#D64550"], legend=False)
    ax.set_xticks([0, 1])
    ax.set_xticklabels(["No Heart Disease (0)", "Heart Disease (1)"])
    for p in ax.patches:
        count = int(p.get_height())
        pct = count / len(df) * 100
        ax.annotate(
            f"{count:,}\n({pct:.1f}%)",
            (p.get_x() + p.get_width() / 2.0, p.get_height()),
            ha="center",
            va="bottom",
            fontsize=10,
            fontweight="bold",
        )
    plt.title("Target Variable Distribution & Class Imbalance", fontsize=13, fontweight="bold")
    plt.xlabel("Target Class")
    plt.ylabel("Number of Records")
    plt.ylim(0, majority_count * 1.15)
    plt.tight_layout()
    plt.savefig(EDA_DIR / "target_distribution.png", dpi=300)
    plt.close()

    # 4. Numerical feature distributions
    fig, axes = plt.subplots(3, 3, figsize=(15, 12))
    axes_flat = axes.flatten()
    for idx, col in enumerate(NUMERIC_FEATURES):
        sns.histplot(df[col], kde=True, bins=25, ax=axes_flat[idx], color="#2E86AB")
        axes_flat[idx].set_title(f"Distribution: {col}", fontweight="bold")
    for idx in range(len(NUMERIC_FEATURES), len(axes_flat)):
        axes_flat[idx].set_visible(False)
    plt.suptitle("Continuous Feature Distributions", fontsize=15, fontweight="bold")
    plt.tight_layout()
    plt.savefig(EDA_DIR / "feature_distributions.png", dpi=300)
    plt.close()

    # 5. Correlation heatmap
    corr = df.corr(numeric_only=True)
    corr.to_csv(EDA_DIR / "correlation_matrix.csv")
    plt.figure(figsize=(15, 11))
    sns.heatmap(corr, cmap="RdBu_r", center=0, annot=True, fmt=".2f", linewidths=0.4)
    plt.title("Feature Correlation Heatmap", fontsize=14, fontweight="bold")
    plt.tight_layout()
    plt.savefig(EDA_DIR / "correlation_heatmap.png", dpi=300)
    plt.close()

    # 6. Outlier inspection (IQR)
    outlier_rows = []
    for col in NUMERIC_FEATURES:
        q1 = df[col].quantile(0.25)
        q3 = df[col].quantile(0.75)
        iqr = q3 - q1
        lower = q1 - 1.5 * iqr
        upper = q3 + 1.5 * iqr
        count = int(((df[col] < lower) | (df[col] > upper)).sum())
        outlier_rows.append(
            {
                "Feature": col,
                "Q1": round(float(q1), 2),
                "Q3": round(float(q3), 2),
                "IQR": round(float(iqr), 2),
                "Lower_Limit": round(float(lower), 2),
                "Upper_Limit": round(float(upper), 2),
                "Outlier_Count": count,
                "Outlier_Pct": round(count / len(df) * 100, 2),
            }
        )
    outlier_df = pd.DataFrame(outlier_rows)
    outlier_df.to_csv(EDA_DIR / "outlier_inspection.csv", index=False)

    # 7. Clinical numeric features vs target boxplots
    for col in ["age", "cholesterol", "resting_bp", "bmi", "max_heart_rate", "oldpeak"]:
        plt.figure(figsize=(7, 4.5))
        sns.boxplot(data=df, x=TARGET, y=col, hue=TARGET, palette=["#2E86AB", "#D64550"], legend=False)
        plt.xticks([0, 1], ["No Heart Disease (0)", "Heart Disease (1)"])
        plt.title(f"{col} by Heart Disease Status", fontweight="bold")
        plt.tight_layout()
        plt.savefig(EDA_DIR / f"{col}_vs_target.png", dpi=300)
        plt.close()

    # 8. Categorical disease rate summary
    cat_summary = []
    for col in CATEGORICAL_FEATURES:
        rates = df.groupby(col)[TARGET].agg(["count", "mean"]).reset_index()
        for _, row in rates.iterrows():
            cat_summary.append(
                {
                    "Feature": col,
                    "Category_Code": int(row[col]),
                    "Record_Count": int(row["count"]),
                    "Heart_Disease_Rate": round(float(row["mean"]), 4),
                }
            )
    pd.DataFrame(cat_summary).to_csv(EDA_DIR / "categorical_target_rates.csv", index=False)

    # 9. Save EDA JSON summary
    eda_summary = {
        "rows": int(len(df)),
        "columns": int(len(df.columns)),
        "feature_count": int(len(df.columns) - 1),
        "numeric_features": len(NUMERIC_FEATURES),
        "categorical_features": len(CATEGORICAL_FEATURES),
        "missing_values": total_missing,
        "duplicate_rows": duplicate_count,
        "class_0_count": int(target_counts.get(0, 0)),
        "class_1_count": int(target_counts.get(1, 0)),
        "class_0_pct": float(target_pct.get(0, 0.0)),
        "class_1_pct": float(target_pct.get(1, 0.0)),
        "imbalance_ratio": imbalance_ratio,
        "total_iqr_outliers": int(outlier_df["Outlier_Count"].sum()),
    }
    with open(EDA_DIR / "eda_summary.json", "w", encoding="utf-8") as f:
        json.dump(eda_summary, f, indent=2)

    logger.info(
        "EDA completed: %d rows, %d cols, %d missing, %d duplicates, imbalance ratio %.2f:1",
        eda_summary["rows"],
        eda_summary["columns"],
        total_missing,
        duplicate_count,
        imbalance_ratio,
    )


if __name__ == "__main__":
    main()
