# ❤️ Heart Disease Risk Prediction & Explainable AI Platform

An end-to-end, production-ready Machine Learning and Explainable AI (XAI) web application for heart disease risk screening, built with **Python**, **Scikit-Learn**, **XGBoost**, **LightGBM**, **SHAP**, **Plotly**, and **Streamlit**.

---

## 1. Project Overview

This project upgrades a baseline heart disease classifier into a modular, reproducible Data Science & MLOps system. It includes automated Exploratory Data Analysis (EDA), leak-free preprocessing, 5-fold Stratified Cross-Validation across 8 algorithms, hyperparameter tuning with `RandomizedSearchCV`, global and local SHAP explainability, automated `pytest` verification, and a 6-page interactive Streamlit dashboard ready for Streamlit Community Cloud deployment.

## 2. Problem Statement

Cardiovascular disease is a leading cause of mortality worldwide. Early risk screening can support timely clinical follow-up. In medical risk-screening tasks, **False Negatives** (missing a high-risk patient) carry much higher clinical cost than False Positives. Therefore, this project optimizes and selects models using **Recall**, **ROC-AUC**, **PR-AUC**, and **F1-Score** rather than Accuracy alone.

## 3. Dataset Description

- **Source File:** `heart_disease_prediction_10000.csv`
- **Records:** 10,000 patient records
- **Columns:** 20 (19 clinical/lifestyle features + 1 binary target `heart_disease`)
- **Missing Values:** 0 | **Duplicate Rows:** 0
- **Target Distribution:**
  - Class `1` (Heart Disease): 8,039 records (80.39%)
  - Class `0` (No Heart Disease): 1,961 records (19.61%)
  - Imbalance Ratio: 4.10 : 1

| Feature Group | Features |
|---|---|
| **Continuous (7)** | `age`, `resting_bp`, `cholesterol`, `max_heart_rate`, `oldpeak`, `bmi`, `physical_activity` |
| **Categorical / Coded (12)** | `sex`, `chest_pain_type`, `fasting_blood_sugar`, `resting_ecg`, `exercise_angina`, `st_slope`, `num_major_vessels`, `thalassemia`, `smoking`, `diabetes`, `hypertension`, `family_history` |

## 4. Technologies Used

- **Language:** Python 3.12
- **Data & ML:** Pandas, NumPy, Scikit-Learn, XGBoost, LightGBM, Joblib
- **Explainable AI:** SHAP (`TreeExplainer`), Permutation Importance
- **Visualization & UI:** Streamlit, Plotly, Matplotlib, Seaborn
- **Testing & Quality:** Pytest, `pathlib`, structured logging, JSON model metadata

## 5. Project Architecture

```text
Heart Disease Prediction/
├── app.py                              # Main 6-page Streamlit dashboard
├── heart_disease_prediction_10000.csv  # Dataset (10,000 rows, 20 columns)
├── requirements.txt                    # Streamlit Community Cloud dependencies
├── LICENSE                             # MIT License
├── README.md
├── model/
│   ├── best_model.pkl                  # Best tuned sklearn Pipeline
│   ├── preprocessor.pkl                # Fitted ColumnTransformer
│   └── model_metadata.json             # Versions, schema, params, CV & test metrics
├── src/
│   ├── config.py                       # Centralized paths, constants, feature schema
│   ├── utils/logger.py                 # Structured logging
│   ├── eda/run_eda.py                  # Automated EDA & visualizations
│   ├── preprocessing/
│   │   ├── pipeline.py                 # Leak-free preprocessing, VIF, input validation
│   │   └── prepare_data.py             # Preprocessing CLI runner
│   ├── models/
│   │   ├── train_models.py             # 5-fold Stratified CV + RandomizedSearchCV
│   │   ├── evaluate_model.py           # Test metrics, ROC/PR curves, confusion matrix
│   │   ├── explain_model.py            # Permutation Importance + SHAP global analysis
│   │   └── predictor.py                # Cached inference & local SHAP explanations
│   └── app/
│       ├── styles.py                   # Custom clinical UI CSS & KPI components
│       └── pages/                      # 6 modular Streamlit pages
├── reports/                            # Generated EDA, preprocessing, model & XAI reports
├── docs/screenshots/                   # Application screenshots
└── tests/test_pipeline.py              # Automated pytest unit & integration tests
```

## 6. Exploratory Data Analysis

Running `python -m src.eda.run_eda` audits data quality and exports charts to `reports/eda/`:
- Missing value & duplicate checks (0 missing, 0 duplicates)
- IQR outlier inspection across all 7 continuous features (0 IQR outliers detected)
- Target class distribution & imbalance ratio (4.10 : 1)
- Continuous feature distributions, boxplots vs target, and full correlation heatmap

## 7. Feature Engineering & Preprocessing

- **Leak-Free Split:** Stratified 80/20 train-test split (`8,000` train / `2,000` test, `random_state=42`).
- **Numerical Pipeline:** Median `SimpleImputer` + `StandardScaler` (7 features).
- **Categorical Pipeline:** Mode `SimpleImputer` + `OneHotEncoder(handle_unknown="ignore", sparse_output=False)` (12 features -> 31 encoded columns, 38 total processed features).
- **Multicollinearity Check:** Variance Inflation Factor (VIF) computed on training continuous features (`max VIF = 1.00`, confirming no multicollinearity).
- **Feature Selection Audit:** Mutual Information ranking saved to `reports/preprocessing/mutual_info_ranking.csv`.

## 8. Model Training

8 classification algorithms (+ `DummyClassifier` baseline) are benchmarked using **5-fold Stratified Cross-Validation** on the training split, with class imbalance handled via `class_weight="balanced"` / `scale_pos_weight`. The top 4 ensemble/boosting models are tuned with `RandomizedSearchCV`:
- **Selected Best Model:** `Gradient Boosting (Tuned)` (`n_estimators=150`, `max_depth=4`, `learning_rate=0.15`, `subsample=0.8`)

## 9. Model Comparison

Held-out test set results (`2,000` samples) from `reports/models/test_model_comparison.csv`:

| Model | Accuracy | Precision | Recall | F1-Score | ROC-AUC | PR-AUC | False Negatives |
|---|---:|---:|---:|---:|---:|---:|---:|
| **Gradient Boosting (Tuned)** | **0.9990** | **0.9988** | **1.0000** | **0.9994** | **1.0000** | **1.0000** | **0** |
| Gradient Boosting | 0.9975 | 0.9969 | 1.0000 | 0.9984 | 1.0000 | 1.0000 | 0 |
| XGBoost | 0.9955 | 0.9994 | 0.9950 | 0.9972 | 1.0000 | 1.0000 | 8 |
| LightGBM | 0.9955 | 0.9981 | 0.9963 | 0.9972 | 0.9998 | 0.9999 | 6 |
| Random Forest | 0.9335 | 0.9251 | 0.9981 | 0.9602 | 0.9908 | 0.9977 | 3 |
| Decision Tree | 0.9305 | 0.9582 | 0.9552 | 0.9567 | 0.8922 | 0.9513 | 72 |
| SVM | 0.9065 | 0.9778 | 0.9042 | 0.9396 | 0.9736 | 0.9936 | 154 |
| KNN | 0.8915 | 0.9055 | 0.9658 | 0.9347 | 0.9229 | 0.9749 | 55 |
| Logistic Regression | 0.8895 | 0.9826 | 0.8781 | 0.9274 | 0.9691 | 0.9924 | 196 |

## 10. Model Evaluation

- **Test Confusion Matrix (`Gradient Boosting (Tuned)`):** `0` False Negatives and `2` False Positives out of `2,000` test patients.
- **Why Recall Matters:** Achieving `100.00%` Recall on the test set ensures no positive heart disease cases in the test cohort are missed, while maintaining `99.88%` Precision.
- ROC curves, Precision-Recall curves, and full classification reports are saved in `reports/models/` and rendered interactively in the dashboard.

## 11. Explainable AI

- **Global Explainability:** Computed via **SHAP (`TreeExplainer`)** (aggregated back to the 19 raw clinical features) and **Permutation Importance** (PR-AUC drop).
- **Local Explainability:** Every prediction in the Streamlit app displays a live SHAP contribution bar chart showing which patient features pushed risk higher or lower.

## 12. Screenshots

Application screenshots are stored in `docs/screenshots/`.

## 13. Installation Guide

```powershell
git clone https://github.com/shivamprajapati10/Heart-Disease-Prediction-Using-Machine-Learning.git
cd "Heart Disease Prediction"
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

## 14. How to Run

**Run the full ML pipeline (optional — trained artifacts are already included):**
```powershell
python -m src.eda.run_eda
python -m src.preprocessing.prepare_data
python -m src.models.train_models
python -m src.models.evaluate_model
python -m src.models.explain_model
```

**Run the automated test suite:**
```powershell
pytest -v tests/test_pipeline.py
```

**Launch the Streamlit dashboard:**
```powershell
streamlit run app.py
```

## 15. Live Demo (Streamlit Community Cloud)

1. Push this repository to GitHub.
2. Go to [share.streamlit.io](https://share.streamlit.io) and click **New app**.
3. Select the repository, branch `main`, and main file path `app.py`.
4. Click **Deploy** (dependencies are automatically installed from `requirements.txt`, and `model/best_model.pkl` loads directly without retraining).

## 16. Limitations and Disclaimer

> **Medical Disclaimer:** This project is developed strictly for **educational and portfolio demonstration purposes**. It does **not** provide a medical diagnosis and is **not** a substitute for professional medical advice, clinical testing, or treatment from a qualified healthcare provider.

## 17. Future Improvements

- Calibrate predicted probabilities using `CalibratedClassifierCV` on external clinical cohorts.
- Add batch CSV upload prediction support with downloadable risk reports.
- Integrate CI/CD GitHub Actions to run `pytest` and linting on every pull request.
