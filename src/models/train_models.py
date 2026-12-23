"""Model training, Stratified K-Fold CV comparison, hyperparameter tuning, and model saving."""

from datetime import datetime, timezone
import json
import platform
from typing import Any

import joblib
import lightgbm as lgb
import numpy as np
import pandas as pd
import sklearn
import xgboost as xgb
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    balanced_accuracy_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import RandomizedSearchCV, StratifiedKFold, cross_validate
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier

from src.config import (
    ALL_FEATURES,
    BEST_MODEL_PATH,
    CATEGORICAL_FEATURES,
    MODEL_METADATA_PATH,
    MODEL_REPORTS_DIR,
    N_SPLITS,
    NUMERIC_FEATURES,
    PREPROCESSOR_PATH,
    RANDOM_STATE,
    ensure_directories,
)
from src.preprocessing.pipeline import (
    build_preprocessor,
    load_and_validate_dataset,
    split_data,
)
from src.utils.logger import get_logger

logger = get_logger(__name__)


def get_candidate_models(scale_pos_weight: float) -> dict[str, Any]:
    """Return dictionary of baseline and candidate classifiers."""
    return {
        "Dummy Baseline": DummyClassifier(strategy="most_frequent"),
        "Logistic Regression": LogisticRegression(
            max_iter=2000,
            class_weight="balanced",
            random_state=RANDOM_STATE,
        ),
        "Decision Tree": DecisionTreeClassifier(
            class_weight="balanced",
            random_state=RANDOM_STATE,
        ),
        "Random Forest": RandomForestClassifier(
            n_estimators=200,
            class_weight="balanced_subsample",
            random_state=RANDOM_STATE,
            n_jobs=-1,
        ),
        "SVM": SVC(
            class_weight="balanced",
            probability=True,
            random_state=RANDOM_STATE,
        ),
        "KNN": KNeighborsClassifier(
            n_neighbors=7,
            weights="distance",
        ),
        "Gradient Boosting": GradientBoostingClassifier(
            random_state=RANDOM_STATE,
        ),
        "XGBoost": xgb.XGBClassifier(
            n_estimators=200,
            learning_rate=0.08,
            max_depth=4,
            scale_pos_weight=scale_pos_weight,
            eval_metric="logloss",
            random_state=RANDOM_STATE,
            n_jobs=-1,
        ),
        "LightGBM": lgb.LGBMClassifier(
            n_estimators=200,
            learning_rate=0.08,
            class_weight="balanced",
            random_state=RANDOM_STATE,
            n_jobs=-1,
            verbose=-1,
        ),
    }


def run_cross_validation(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    models: dict[str, Any],
    cv: StratifiedKFold,
) -> pd.DataFrame:
    """Run Stratified K-Fold CV across all models and return leaderboard DataFrame."""
    scoring = {
        "accuracy": "accuracy",
        "precision": "precision",
        "recall": "recall",
        "f1": "f1",
        "roc_auc": "roc_auc",
        "pr_auc": "average_precision",
    }

    rows: list[dict[str, Any]] = []
    for model_name, classifier in models.items():
        logger.info("Cross-validating %s (%d folds)...", model_name, N_SPLITS)
        pipeline = Pipeline(
            steps=[
                ("preprocessor", build_preprocessor()),
                ("classifier", classifier),
            ]
        )
        scores = cross_validate(
            pipeline,
            X_train,
            y_train,
            cv=cv,
            scoring=scoring,
            n_jobs=1,
            return_train_score=False,
            error_score="raise",
        )
        row: dict[str, Any] = {"Model": model_name}
        for metric in scoring:
            vals = scores[f"test_{metric}"]
            row[f"{metric}_mean"] = float(np.mean(vals))
            row[f"{metric}_std"] = float(np.std(vals))
        row["fit_time_mean"] = float(np.mean(scores["fit_time"]))
        rows.append(row)

    results_df = (
        pd.DataFrame(rows)
        .sort_values(by=["roc_auc_mean", "recall_mean", "pr_auc_mean"], ascending=False)
        .reset_index(drop=True)
    )
    results_df.to_csv(MODEL_REPORTS_DIR / "model_comparison.csv", index=False)
    return results_df


def tune_top_models(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    cv: StratifiedKFold,
    scale_pos_weight: float,
) -> tuple[dict[str, Pipeline], pd.DataFrame]:
    """Hyperparameter tune top gradient-boosted and ensemble models with RandomizedSearchCV."""
    search_configs: dict[str, tuple[Any, dict[str, list[Any]]]] = {
        "Gradient Boosting (Tuned)": (
            GradientBoostingClassifier(random_state=RANDOM_STATE),
            {
                "classifier__n_estimators": [100, 150, 200],
                "classifier__learning_rate": [0.05, 0.1, 0.15],
                "classifier__max_depth": [3, 4, 5],
                "classifier__subsample": [0.8, 1.0],
            },
        ),
        "XGBoost (Tuned)": (
            xgb.XGBClassifier(
                scale_pos_weight=scale_pos_weight,
                eval_metric="logloss",
                random_state=RANDOM_STATE,
                n_jobs=-1,
            ),
            {
                "classifier__n_estimators": [150, 250, 350],
                "classifier__learning_rate": [0.03, 0.06, 0.1],
                "classifier__max_depth": [3, 4, 5],
                "classifier__subsample": [0.8, 1.0],
                "classifier__colsample_bytree": [0.8, 1.0],
            },
        ),
        "LightGBM (Tuned)": (
            lgb.LGBMClassifier(
                class_weight="balanced",
                random_state=RANDOM_STATE,
                n_jobs=-1,
                verbose=-1,
            ),
            {
                "classifier__n_estimators": [150, 250, 350],
                "classifier__learning_rate": [0.03, 0.06, 0.1],
                "classifier__num_leaves": [15, 31, 63],
                "classifier__max_depth": [-1, 5, 8],
            },
        ),
        "Random Forest (Tuned)": (
            RandomForestClassifier(
                class_weight="balanced_subsample",
                random_state=RANDOM_STATE,
                n_jobs=-1,
            ),
            {
                "classifier__n_estimators": [200, 300],
                "classifier__max_depth": [None, 12, 20],
                "classifier__min_samples_split": [2, 5, 10],
            },
        ),
    }

    tuned_pipelines: dict[str, Pipeline] = {}
    tuning_rows: list[dict[str, Any]] = []

    for name, (estimator, param_dist) in search_configs.items():
        logger.info("Hyperparameter tuning %s...", name)
        pipe = Pipeline(
            steps=[
                ("preprocessor", build_preprocessor()),
                ("classifier", estimator),
            ]
        )
        search = RandomizedSearchCV(
            estimator=pipe,
            param_distributions=param_dist,
            n_iter=5,
            scoring={"roc_auc": "roc_auc", "recall": "recall", "f1": "f1"},
            refit="roc_auc",
            cv=cv,
            random_state=RANDOM_STATE,
            n_jobs=-1,
            verbose=0,
        )
        search.fit(X_train, y_train)
        tuned_pipelines[name] = search.best_estimator_

        best_idx = search.best_index_
        tuning_rows.append(
            {
                "Model": name,
                "CV_ROC_AUC": float(search.cv_results_["mean_test_roc_auc"][best_idx]),
                "CV_Recall": float(search.cv_results_["mean_test_recall"][best_idx]),
                "CV_F1": float(search.cv_results_["mean_test_f1"][best_idx]),
                "Best_Params": json.dumps(search.best_params_),
            }
        )

    tuning_df = (
        pd.DataFrame(tuning_rows)
        .sort_values(by=["CV_ROC_AUC", "CV_Recall"], ascending=False)
        .reset_index(drop=True)
    )
    tuning_df.to_csv(MODEL_REPORTS_DIR / "hyperparameter_tuning_results.csv", index=False)
    return tuned_pipelines, tuning_df


def main() -> None:
    """Train, compare, tune, select, and persist the best model with metadata."""
    ensure_directories()
    _, X, y = load_and_validate_dataset()
    X_train, X_test, y_train, y_test = split_data(X, y)

    neg_count = int((y_train == 0).sum())
    pos_count = int((y_train == 1).sum())
    scale_pos_weight = neg_count / max(pos_count, 1)

    cv = StratifiedKFold(n_splits=N_SPLITS, shuffle=True, random_state=RANDOM_STATE)
    models = get_candidate_models(scale_pos_weight)

    cv_df = run_cross_validation(X_train, y_train, models, cv)
    logger.info("Cross-validation leaderboard:\n%s", cv_df[["Model", "accuracy_mean", "recall_mean", "f1_mean", "roc_auc_mean", "pr_auc_mean"]].round(4).to_string(index=False))

    tuned_pipelines, tuning_df = tune_top_models(X_train, y_train, cv, scale_pos_weight)
    logger.info("Tuning results:\n%s", tuning_df[["Model", "CV_ROC_AUC", "CV_Recall", "CV_F1"]].round(4).to_string(index=False))

    # Evaluate tuned models on test split to verify generalization and select best
    best_name = ""
    best_pipeline: Pipeline | None = None
    best_score_tuple = (-1.0, -1.0, -1.0)
    best_test_metrics: dict[str, float] = {}

    for name, pipe in tuned_pipelines.items():
        y_pred = pipe.predict(X_test)
        y_prob = pipe.predict_proba(X_test)[:, 1]
        metrics = {
            "accuracy": float(accuracy_score(y_test, y_pred)),
            "balanced_accuracy": float(balanced_accuracy_score(y_test, y_pred)),
            "precision": float(precision_score(y_test, y_pred, zero_division=0)),
            "recall": float(recall_score(y_test, y_pred, zero_division=0)),
            "f1_score": float(f1_score(y_test, y_pred, zero_division=0)),
            "roc_auc": float(roc_auc_score(y_test, y_prob)),
            "pr_auc": float(average_precision_score(y_test, y_prob)),
        }
        # Medical selection criterion: prioritize ROC-AUC, Recall (low false negatives), and F1
        score_tuple = (
            round(metrics["roc_auc"], 5),
            round(metrics["recall"], 5),
            round(metrics["f1_score"], 5),
        )
        if score_tuple > best_score_tuple:
            best_score_tuple = score_tuple
            best_name = name
            best_pipeline = pipe
            best_test_metrics = metrics

    assert best_pipeline is not None
    joblib.dump(best_pipeline, BEST_MODEL_PATH)
    joblib.dump(best_pipeline.named_steps["preprocessor"], PREPROCESSOR_PATH)

    best_cv_row = tuning_df.loc[tuning_df["Model"] == best_name].iloc[0]
    metadata = {
        "model_name": best_name,
        "classifier_class": type(best_pipeline.named_steps["classifier"]).__name__,
        "trained_at_utc": datetime.now(timezone.utc).isoformat(),
        "python_version": platform.python_version(),
        "scikit_learn_version": sklearn.__version__,
        "pandas_version": pd.__version__,
        "numpy_version": np.__version__,
        "xgboost_version": xgb.__version__,
        "lightgbm_version": lgb.__version__,
        "random_state": RANDOM_STATE,
        "n_splits": N_SPLITS,
        "train_samples": int(len(X_train)),
        "test_samples": int(len(X_test)),
        "raw_features": ALL_FEATURES,
        "numeric_features": NUMERIC_FEATURES,
        "categorical_features": CATEGORICAL_FEATURES,
        "encoded_feature_count": int(
            len(best_pipeline.named_steps["preprocessor"].get_feature_names_out())
        ),
        "best_params": json.loads(best_cv_row["Best_Params"]),
        "cv_metrics": {
            "roc_auc": float(best_cv_row["CV_ROC_AUC"]),
            "recall": float(best_cv_row["CV_Recall"]),
            "f1_score": float(best_cv_row["CV_F1"]),
        },
        "test_metrics": best_test_metrics,
    }
    with open(MODEL_METADATA_PATH, "w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=2)

    logger.info(
        "Best model '%s' saved to %s (Test ROC-AUC: %.4f, Recall: %.4f, F1: %.4f)",
        best_name,
        BEST_MODEL_PATH,
        best_test_metrics["roc_auc"],
        best_test_metrics["recall"],
        best_test_metrics["f1_score"],
    )


if __name__ == "__main__":
    main()
