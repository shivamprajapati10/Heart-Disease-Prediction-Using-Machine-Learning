
# ============================================================
# HEART DISEASE PREDICTION
# PHASE 1: EXPLORATORY DATA ANALYSIS (EDA)
# ============================================================

from pathlib import Path

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

# ------------------------------------------------------------
# 1. PROJECT CONFIGURATION
# ------------------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parent.parent

DATA_PATH = PROJECT_ROOT / "heart_disease_prediction_10000.csv"

REPORT_DIR = PROJECT_ROOT / "reports" / "eda"
REPORT_DIR.mkdir(parents=True, exist_ok=True)

TARGET = "heart_disease"

sns.set_theme(style="whitegrid")

# ------------------------------------------------------------
# 2. LOAD DATASET
# ------------------------------------------------------------

if not DATA_PATH.exists():
    raise FileNotFoundError(f"Dataset not found: {DATA_PATH}")

df = pd.read_csv(DATA_PATH)

print("\n========== DATASET OVERVIEW ==========")

print("Dataset shape:", df.shape)
print("\nColumn names:")
print(df.columns.tolist())

print("\nFirst five records:")
print(df.head())

print("\nLast five records:")
print(df.tail())

# ------------------------------------------------------------
# 3. DATA TYPES
# ------------------------------------------------------------

print("\n========== DATA TYPES ==========")

print(df.dtypes)

# ------------------------------------------------------------
# 4. MISSING VALUES
# ------------------------------------------------------------

print("\n========== MISSING VALUES ==========")

missing = pd.DataFrame({
    "Missing Count": df.isnull().sum(),
    "Missing Percentage": df.isnull().mean() * 100
})

print(missing)

missing.to_csv(REPORT_DIR / "missing_values.csv")

# ------------------------------------------------------------
# 5. DUPLICATE RECORDS
# ------------------------------------------------------------

print("\n========== DUPLICATE RECORDS ==========")

duplicate_count = df.duplicated().sum()

print("Duplicate rows:", duplicate_count)

# ------------------------------------------------------------
# 6. STATISTICAL SUMMARY
# ------------------------------------------------------------

print("\n========== STATISTICAL SUMMARY ==========")

print(df.describe().T)

df.describe().T.to_csv(
    REPORT_DIR / "statistical_summary.csv"
)

# ------------------------------------------------------------
# 7. TARGET VARIABLE DISTRIBUTION
# ------------------------------------------------------------

print("\n========== TARGET DISTRIBUTION ==========")

if TARGET not in df.columns:
    raise ValueError(f"Target column '{TARGET}' not found.")

print(df[TARGET].value_counts(dropna=False))

print("\nTarget percentages:")
print(df[TARGET].value_counts(normalize=True, dropna=False) * 100)

plt.figure(figsize=(7, 5))

sns.countplot(
    data=df,
    x=TARGET
)

plt.title("Heart Disease Target Distribution")
plt.xlabel("Heart Disease Class")
plt.ylabel("Number of Records")

plt.tight_layout()

plt.savefig(
    REPORT_DIR / "target_distribution.png",
    dpi=300
)

plt.close()

# ------------------------------------------------------------
# 8. NUMERICAL FEATURE DISTRIBUTIONS
# ------------------------------------------------------------

numeric_columns = df.select_dtypes(
    include=np.number
).columns.tolist()

df[numeric_columns].hist(
    figsize=(18, 15),
    bins=25,
    edgecolor="black"
)

plt.suptitle(
    "Numerical Feature Distributions",
    fontsize=16
)

plt.tight_layout()

plt.savefig(
    REPORT_DIR / "feature_distributions.png",
    dpi=300
)

plt.close()

# ------------------------------------------------------------
# 9. CORRELATION ANALYSIS
# ------------------------------------------------------------

correlation = df.corr(numeric_only=True)

plt.figure(figsize=(16, 12))

sns.heatmap(
    correlation,
    cmap="coolwarm",
    annot=True,
    fmt=".2f",
    linewidths=0.5
)

plt.title("Feature Correlation Heatmap")

plt.tight_layout()

plt.savefig(
    REPORT_DIR / "correlation_heatmap.png",
    dpi=300
)

plt.close()

print("\n========== CORRELATION WITH TARGET ==========")

print(
    correlation[TARGET]
    .sort_values(ascending=False)
)

# ------------------------------------------------------------
# 10. OUTLIER INSPECTION USING IQR
# ------------------------------------------------------------

print("\n========== OUTLIER INSPECTION ==========")

outlier_results = []

for column in numeric_columns:

    Q1 = df[column].quantile(0.25)
    Q3 = df[column].quantile(0.75)

    IQR = Q3 - Q1

    lower_limit = Q1 - 1.5 * IQR
    upper_limit = Q3 + 1.5 * IQR

    outliers = (
        (df[column] < lower_limit) |
        (df[column] > upper_limit)
    ).sum()

    outlier_results.append({
        "Feature": column,
        "Lower Limit": lower_limit,
        "Upper Limit": upper_limit,
        "Outlier Count": outliers
    })

outlier_df = pd.DataFrame(outlier_results)

print(outlier_df)

outlier_df.to_csv(
    REPORT_DIR / "outlier_inspection.csv",
    index=False
)

# ------------------------------------------------------------
# 11. FEATURE VS TARGET ANALYSIS
# ------------------------------------------------------------

for column in ["age", "cholesterol", "resting_bp", "bmi"]:

    if column in df.columns:

        plt.figure(figsize=(8, 5))

        sns.boxplot(
            data=df,
            x=TARGET,
            y=column
        )

        plt.title(f"{column} vs Heart Disease")

        plt.tight_layout()

        plt.savefig(
            REPORT_DIR / f"{column}_vs_target.png",
            dpi=300
        )

        plt.close()

# ------------------------------------------------------------
# 12. SAVE DATA QUALITY REPORT
# ------------------------------------------------------------

print("\n========== EDA COMPLETED ==========")

print("Dataset rows:", len(df))
print("Dataset columns:", len(df.columns))
print("Missing values:", df.isnull().sum().sum())
print("Duplicate records:", duplicate_count)

print("\nReports saved at:")
print(REPORT_DIR)
