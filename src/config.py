"""Centralized configuration, paths, and feature schema for Heart Disease Prediction."""

from pathlib import Path
from typing import Any

ROOT: Path = Path(__file__).resolve().parents[1]

DATA_PATH: Path = ROOT / "heart_disease_prediction_10000.csv"
MODEL_DIR: Path = ROOT / "model"
BEST_MODEL_PATH: Path = MODEL_DIR / "best_model.pkl"
PREPROCESSOR_PATH: Path = MODEL_DIR / "preprocessor.pkl"
MODEL_METADATA_PATH: Path = MODEL_DIR / "model_metadata.json"

REPORTS_DIR: Path = ROOT / "reports"
EDA_DIR: Path = REPORTS_DIR / "eda"
PREPROCESSING_DIR: Path = REPORTS_DIR / "preprocessing"
MODEL_REPORTS_DIR: Path = REPORTS_DIR / "models"
EXPLAINABILITY_DIR: Path = REPORTS_DIR / "explainability"

TARGET: str = "heart_disease"
RANDOM_STATE: int = 42
TEST_SIZE: float = 0.20
N_SPLITS: int = 5

NUMERIC_FEATURES: list[str] = [
    "age",
    "resting_bp",
    "cholesterol",
    "max_heart_rate",
    "oldpeak",
    "bmi",
    "physical_activity",
]

CATEGORICAL_FEATURES: list[str] = [
    "sex",
    "chest_pain_type",
    "fasting_blood_sugar",
    "resting_ecg",
    "exercise_angina",
    "st_slope",
    "num_major_vessels",
    "thalassemia",
    "smoking",
    "diabetes",
    "hypertension",
    "family_history",
]

ALL_FEATURES: list[str] = NUMERIC_FEATURES + CATEGORICAL_FEATURES

FEATURE_SCHEMA: dict[str, dict[str, Any]] = {
    "age": {
        "label": "Age (years)",
        "type": "int",
        "min": 18,
        "max": 90,
        "default": 54,
        "help": "Patient age in years (training range: 18–90).",
    },
    "sex": {
        "label": "Sex",
        "type": "categorical",
        "options": {"Female": 0, "Male": 1},
        "default": "Male",
        "help": "Biological sex (Female = 0, Male = 1).",
    },
    "bmi": {
        "label": "BMI (kg/m²)",
        "type": "float",
        "min": 16.0,
        "max": 40.0,
        "default": 26.5,
        "help": "Body Mass Index in kg/m² (training range: 16.0–40.0).",
    },
    "chest_pain_type": {
        "label": "Chest Pain Type",
        "type": "categorical",
        "options": {
            "Typical angina": 0,
            "Atypical angina": 1,
            "Non-anginal pain": 2,
            "Asymptomatic": 3,
        },
        "default": "Typical angina",
        "help": "Type of chest pain reported by the patient.",
    },
    "resting_bp": {
        "label": "Resting Blood Pressure (mmHg)",
        "type": "int",
        "min": 90,
        "max": 180,
        "default": 130,
        "help": "Resting systolic blood pressure in mmHg (training range: 90–180).",
    },
    "cholesterol": {
        "label": "Serum Cholesterol (mg/dL)",
        "type": "int",
        "min": 120,
        "max": 360,
        "default": 230,
        "help": "Serum cholesterol level in mg/dL (training range: 120–360).",
    },
    "fasting_blood_sugar": {
        "label": "Fasting Blood Sugar > 120 mg/dL",
        "type": "categorical",
        "options": {"No": 0, "Yes": 1},
        "default": "No",
        "help": "Whether fasting blood sugar exceeds 120 mg/dL.",
    },
    "resting_ecg": {
        "label": "Resting ECG Result",
        "type": "categorical",
        "options": {
            "Normal": 0,
            "ST-T wave abnormality": 1,
            "Left ventricular hypertrophy": 2,
        },
        "default": "Normal",
        "help": "Resting electrocardiographic measurement.",
    },
    "max_heart_rate": {
        "label": "Maximum Heart Rate (bpm)",
        "type": "int",
        "min": 70,
        "max": 202,
        "default": 145,
        "help": "Maximum heart rate achieved during exercise (training range: 70–202).",
    },
    "exercise_angina": {
        "label": "Exercise-Induced Angina",
        "type": "categorical",
        "options": {"No": 0, "Yes": 1},
        "default": "No",
        "help": "Whether chest pain occurs during physical exertion.",
    },
    "oldpeak": {
        "label": "Oldpeak (ST Depression)",
        "type": "float",
        "min": 0.0,
        "max": 6.0,
        "default": 1.2,
        "help": "ST depression induced by exercise relative to rest (training range: 0.0–6.0).",
    },
    "st_slope": {
        "label": "ST Segment Slope",
        "type": "categorical",
        "options": {"Upsloping": 0, "Flat": 1, "Downsloping": 2},
        "default": "Flat",
        "help": "Slope of the peak exercise ST segment.",
    },
    "num_major_vessels": {
        "label": "Major Vessels Colored by Fluoroscopy",
        "type": "categorical",
        "options": {"0": 0, "1": 1, "2": 2, "3": 3},
        "default": "0",
        "help": "Number of major vessels (0–3) colored by fluoroscopy.",
    },
    "thalassemia": {
        "label": "Thalassemia Test Result",
        "type": "categorical",
        "options": {
            "Normal": 1,
            "Fixed defect": 2,
            "Reversible defect": 3,
        },
        "default": "Normal",
        "help": "Thalassemia blood disorder test result.",
    },
    "smoking": {
        "label": "Current Smoker",
        "type": "categorical",
        "options": {"No": 0, "Yes": 1},
        "default": "No",
        "help": "Current smoking status.",
    },
    "diabetes": {
        "label": "Diagnosed Diabetes",
        "type": "categorical",
        "options": {"No": 0, "Yes": 1},
        "default": "No",
        "help": "History of diagnosed diabetes.",
    },
    "hypertension": {
        "label": "Diagnosed Hypertension",
        "type": "categorical",
        "options": {"No": 0, "Yes": 1},
        "default": "No",
        "help": "History of diagnosed hypertension.",
    },
    "family_history": {
        "label": "Family History of Heart Disease",
        "type": "categorical",
        "options": {"No": 0, "Yes": 1},
        "default": "No",
        "help": "Family history of cardiovascular disease.",
    },
    "physical_activity": {
        "label": "Physical Activity Level (0–10)",
        "type": "float",
        "min": 0.0,
        "max": 10.0,
        "default": 5.0,
        "help": "Self-reported physical activity score from 0 (sedentary) to 10 (very active).",
    },
}

MEDICAL_DISCLAIMER: str = (
    "For educational and portfolio demonstration purposes only. "
    "This machine learning tool does NOT provide a medical diagnosis and is NOT "
    "a substitute for professional medical advice, diagnosis, or treatment."
)

GITHUB_REPO_URL: str = (
    "https://github.com/shivamprajapati10/Heart-Disease-Prediction-Using-Machine-Learning"
)


def ensure_directories() -> None:
    """Create all output directories if they do not exist."""
    for directory in (
        MODEL_DIR,
        EDA_DIR,
        PREPROCESSING_DIR,
        MODEL_REPORTS_DIR,
        EXPLAINABILITY_DIR,
    ):
        directory.mkdir(parents=True, exist_ok=True)
