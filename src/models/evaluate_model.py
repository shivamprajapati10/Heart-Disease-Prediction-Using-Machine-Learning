"""Comprehensive model evaluation on held-out test split (metrics, curves, confusion matrix)."""

import json

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    balanced_accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.pipeline import Pipeline

from src.config import (
    BEST_MODEL_PATH,
    MODEL_METADATA_PATH,
    MODEL_REPORTS_DIR,
    ensure_directories,
)
from src.models.train_models import get_candidate_models
from src.preprocessing.pipeline import (
    build_preprocessor,
    load_and_validate_dataset,
    split_data,
)
from src.utils.logger import get_logger

logger = get_logger(__name__)


def main() -> None:
    """Evaluate all models and the saved best model on the held-out test set."""
    ensure_directories()
    _, X, y = load_and_validate_dataset()
    X_train, X_test, y_train, y_test = split_data(X, y)

    if not BEST_MODEL_PATH.exists():
        raise FileNotFoundError(
            f"Best model not found at {BEST_MODEL_PATH}. Run train_models first."
        )

    best_model: Pipeline = joblib.load(BEST_MODEL_PATH)
    with open(MODEL_METADATA_PATH, encoding="utf-8") as f:
        metadata = json.load(f)
    best_model_name = metadata["model_name"]

    neg_count = int((y_train == 0).sum())
    pos_count = int((y_train == 1).sum())
    scale_pos_weight = neg_count / max(pos_count, 1)

    candidate_models = get_candidate_models(scale_pos_weight)

    test_rows = []
    roc_data: dict[str, dict[str, list[float] | float]] = {}
    pr_data: dict[str, dict[str, list[float] | float]] = {}

    # Evaluate baseline candidates on test set
    for name, clf in candidate_models.items():
        if name == "Dummy Baseline":
            continue
        pipe = Pipeline([("preprocessor", build_preprocessor()), ("classifier", clf)])
        pipe.fit(X_train, y_train)
        y_pred = pipe.predict(X_test)
        y_prob = pipe.predict_proba(X_test)[:, 1]
        cm = confusion_matrix(y_test, y_pred, labels=[0, 1])
        tn, fp, fn, tp = cm.ravel()

        roc_auc = float(roc_auc_score(y_test, y_prob))
        pr_auc = float(average_precision_score(y_test, y_prob))
        test_rows.append(
            {
                "Model": name,
                "Accuracy": float(accuracy_score(y_test, y_pred)),
                "Balanced_Accuracy": float(balanced_accuracy_score(y_test, y_pred)),
                "Precision": float(precision_score(y_test, y_pred, zero_division=0)),
                "Recall": float(recall_score(y_test, y_pred, zero_division=0)),
                "F1_Score": float(f1_score(y_test, y_pred, zero_division=0)),
                "ROC_AUC": roc_auc,
                "PR_AUC": pr_auc,
                "False_Negatives": int(fn),
                "False_Positives": int(fp),
            }
        )
        fpr, tpr, _ = roc_curve(y_test, y_prob)
        roc_data[name] = {"fpr": fpr.tolist(), "tpr": tpr.tolist(), "auc": roc_auc}
        prec, rec, _ = precision_recall_curve(y_test, y_prob)
        pr_data[name] = {"precision": prec.tolist(), "recall": rec.tolist(), "auc": pr_auc}

    # Evaluate saved best tuned model
    y_pred_best = best_model.predict(X_test)
    y_prob_best = best_model.predict_proba(X_test)[:, 1]
    cm_best = confusion_matrix(y_test, y_pred_best, labels=[0, 1])
    tn, fp, fn, tp = cm_best.ravel()
    roc_auc_best = float(roc_auc_score(y_test, y_prob_best))
    pr_auc_best = float(average_precision_score(y_test, y_prob_best))

    test_rows.append(
        {
            "Model": best_model_name,
            "Accuracy": float(accuracy_score(y_test, y_pred_best)),
            "Balanced_Accuracy": float(balanced_accuracy_score(y_test, y_pred_best)),
            "Precision": float(precision_score(y_test, y_pred_best, zero_division=0)),
            "Recall": float(recall_score(y_test, y_pred_best, zero_division=0)),
            "F1_Score": float(f1_score(y_test, y_pred_best, zero_division=0)),
            "ROC_AUC": roc_auc_best,
            "PR_AUC": pr_auc_best,
            "False_Negatives": int(fn),
            "False_Positives": int(fp),
        }
    )
    fpr_b, tpr_b, _ = roc_curve(y_test, y_prob_best)
    roc_data[best_model_name] = {"fpr": fpr_b.tolist(), "tpr": tpr_b.tolist(), "auc": roc_auc_best}
    prec_b, rec_b, _ = precision_recall_curve(y_test, y_prob_best)
    pr_data[best_model_name] = {"precision": prec_b.tolist(), "recall": rec_b.tolist(), "auc": pr_auc_best}

    test_df = (
        pd.DataFrame(test_rows)
        .sort_values(by=["ROC_AUC", "Recall", "F1_Score"], ascending=False)
        .reset_index(drop=True)
    )
    test_df.to_csv(MODEL_REPORTS_DIR / "test_model_comparison.csv", index=False)

    # Save best model confusion matrix, predictions, and classification report
    pd.DataFrame(
        cm_best,
        index=["Actual 0 (No Disease)", "Actual 1 (Heart Disease)"],
        columns=["Predicted 0", "Predicted 1"],
    ).to_csv(MODEL_REPORTS_DIR / "best_model_confusion_matrix.csv")

    pd.DataFrame(
        {
            "actual": y_test.to_numpy(),
            "predicted": y_pred_best,
            "probability_class_1": y_prob_best,
        }
    ).to_csv(MODEL_REPORTS_DIR / "best_model_test_predictions.csv", index=False)

    cls_report = classification_report(
        y_test,
        y_pred_best,
        labels=[0, 1],
        target_names=["No Heart Disease (0)", "Heart Disease (1)"],
        zero_division=0,
    )
    (MODEL_REPORTS_DIR / "classification_report.txt").write_text(cls_report, encoding="utf-8")

    # Save JSON curve data for interactive Plotly charts in Streamlit
    with open(MODEL_REPORTS_DIR / "roc_curves_data.json", "w", encoding="utf-8") as f:
        json.dump(roc_data, f)
    with open(MODEL_REPORTS_DIR / "pr_curves_data.json", "w", encoding="utf-8") as f:
        json.dump(pr_data, f)

    # Plot ROC Curves
    plt.figure(figsize=(8, 6))
    for name, curve in roc_data.items():
        lw = 2.5 if name == best_model_name else 1.3
        plt.plot(curve["fpr"], curve["tpr"], lw=lw, label=f"{name} (AUC={curve['auc']:.4f})")
    plt.plot([0, 1], [0, 1], "k--", lw=1)
    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate (Recall)")
    plt.title("ROC Curves - Held-Out Test Set", fontweight="bold")
    plt.legend(loc="lower right", fontsize=8)
    plt.tight_layout()
    plt.savefig(MODEL_REPORTS_DIR / "roc_curves.png", dpi=300)
    plt.close()

    # Plot Precision-Recall Curves
    plt.figure(figsize=(8, 6))
    for name, curve in pr_data.items():
        lw = 2.5 if name == best_model_name else 1.3
        plt.plot(curve["recall"], curve["precision"], lw=lw, label=f"{name} (AP={curve['auc']:.4f})")
    plt.xlabel("Recall")
    plt.ylabel("Precision")
    plt.title("Precision-Recall Curves - Held-Out Test Set", fontweight="bold")
    plt.legend(loc="lower left", fontsize=8)
    plt.tight_layout()
    plt.savefig(MODEL_REPORTS_DIR / "pr_curves.png", dpi=300)
    plt.close()

    logger.info(
        "Evaluation complete for %s: Accuracy=%.4f, Recall=%.4f, F1=%.4f, ROC-AUC=%.4f, FN=%d, FP=%d",
        best_model_name,
        accuracy_score(y_test, y_pred_best),
        recall_score(y_test, y_pred_best),
        f1_score(y_test, y_pred_best),
        roc_auc_best,
        fn,
        fp,
    )


if __name__ == "__main__":
    main()
