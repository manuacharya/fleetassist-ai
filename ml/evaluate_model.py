
from pathlib import Path

import numpy as np
import pandas as pd

import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report,
    roc_auc_score,
    average_precision_score,
    roc_curve,
    precision_recall_curve
)

from preprocessing import prepare_data
from train_model import get_models


BASE_DIR = Path(__file__).resolve().parent.parent

REPORT_DIR = BASE_DIR / "ml" / "reports"

MODEL_NAME = "Logistic Regression"

sns.set_theme(style="whitegrid")


def calculate_metrics(y_true, probabilities, threshold):

    predictions = (
        probabilities >= threshold
    ).astype(int)

    return {
        "threshold": float(threshold),

        "accuracy": accuracy_score(
            y_true, predictions
        ),

        "precision": precision_score(
            y_true, predictions, zero_division=0
        ),

        "recall": recall_score(
            y_true, predictions, zero_division=0
        ),

        "f1_score": f1_score(
            y_true, predictions, zero_division=0
        )
    }


def main():

    REPORT_DIR.mkdir(
        parents=True, exist_ok=True
    )

    (
        X_train,
        X_val,
        X_test,
        y_train,
        y_val,
        y_test
    ) = prepare_data()

    model = get_models()[MODEL_NAME]

    model.fit(X_train, y_train)

    probabilities = model.predict_proba(
        X_val
    )[:, 1]

    # 1. Evaluate multiple thresholds

    thresholds = np.round(
        np.arange(0.10, 0.91, 0.01), 2
    )

    results = []

    for threshold in thresholds:

        metrics = calculate_metrics(
            y_val,
            probabilities,
            threshold
        )

        results.append(metrics)

    results_df = pd.DataFrame(results)

    results_df.to_csv(
        REPORT_DIR / "threshold_comparison.csv",
        index=False
    )

    # 2. Select the best validation threshold

    best_result = results_df.sort_values(
        ["f1_score", "recall", "threshold"],
        ascending=[False, False, True]
    ).iloc[0]

    best_threshold = float(
        best_result["threshold"]
    )

    default_result = calculate_metrics(
        y_val, probabilities, 0.50
    )

    print("\nDEFAULT THRESHOLD PERFORMANCE")
    print("=" * 50)

    for metric, value in default_result.items():
        print(f"{metric}: {value:.4f}")

    print("\nOPTIMIZED THRESHOLD PERFORMANCE")
    print("=" * 50)

    for metric, value in best_result.items():
        print(f"{metric}: {value:.4f}")

    # 3. Classification report

    predictions = (
        probabilities >= best_threshold
    ).astype(int)

    print("\nVALIDATION CLASSIFICATION REPORT")

    print(
        classification_report(
            y_val,
            predictions,
            target_names=[
                "Not Required",
                "Required"
            ],
            zero_division=0
        )
    )

    print("\nROC-AUC:")

    print(
        round(
            roc_auc_score(
                y_val, probabilities
            ), 4
        )
    )

    print("\nAverage Precision:")

    print(
        round(
            average_precision_score(
                y_val, probabilities
            ), 4
        )
    )

    # 4. Threshold comparison chart

    plt.figure(figsize=(10, 6))

    for metric in [
        "precision", "recall", "f1_score"
    ]:

        plt.plot(
            results_df["threshold"],
            results_df[metric],
            label=metric
        )

    plt.axvline(
        best_threshold,
        linestyle="--",
        label=f"Selected threshold: {best_threshold:.2f}"
    )

    plt.xlabel("Classification Threshold")
    plt.ylabel("Metric Score")
    plt.title("Validation Threshold Optimization")
    plt.legend()
    plt.tight_layout()

    plt.savefig(
        REPORT_DIR / "07_threshold_optimization.png",
        dpi=150
    )

    plt.close()

    # 5. Compare confusion matrices

    fig, axes = plt.subplots(
        1, 2, figsize=(12, 5)
    )

    for threshold, ax in zip(
        [0.50, best_threshold],
        axes
    ):

        predicted = (
            probabilities >= threshold
        ).astype(int)

        matrix = confusion_matrix(
            y_val, predicted,
            labels=[0, 1]
        )

        sns.heatmap(
            matrix,
            annot=True,
            fmt="d",
            cmap="Blues",
            cbar=False,
            ax=ax,
            xticklabels=[
                "Not Required", "Required"
            ],
            yticklabels=[
                "Not Required", "Required"
            ]
        )

        ax.set_title(
            f"Threshold: {threshold:.2f}"
        )

        ax.set_xlabel("Predicted")
        ax.set_ylabel("Actual")

    plt.tight_layout()

    plt.savefig(
        REPORT_DIR / "08_confusion_matrices.png",
        dpi=150
    )

    plt.close()

    # 6. ROC curve

    fpr, tpr, _ = roc_curve(
        y_val, probabilities
    )

    auc = roc_auc_score(
        y_val, probabilities
    )

    plt.figure(figsize=(7, 6))

    plt.plot(
        fpr,
        tpr,
        label=f"ROC-AUC: {auc:.4f}"
    )

    plt.plot(
        [0, 1],
        [0, 1],
        linestyle="--",
        label="Random baseline"
    )

    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")
    plt.title("Validation ROC Curve")
    plt.legend()
    plt.tight_layout()

    plt.savefig(
        REPORT_DIR / "09_roc_curve.png",
        dpi=150
    )

    plt.close()

    # 7. Precision-recall curve

    precision, recall, _ = (
        precision_recall_curve(
            y_val, probabilities
        )
    )

    ap = average_precision_score(
        y_val, probabilities
    )

    plt.figure(figsize=(7, 6))

    plt.plot(
        recall,
        precision,
        label=f"Average Precision: {ap:.4f}"
    )

    plt.axhline(
        y_val.mean(),
        linestyle="--",
        label="Positive class prevalence"
    )

    plt.xlabel("Recall")
    plt.ylabel("Precision")
    plt.title("Validation Precision-Recall Curve")
    plt.legend()
    plt.tight_layout()

    plt.savefig(
        REPORT_DIR / "10_precision_recall_curve.png",
        dpi=150
    )

    plt.close()

    print("\nModel evaluation completed.")
    print(f"Selected threshold: {best_threshold:.2f}")
    print(f"Reports saved to: {REPORT_DIR}")
    print("Test dataset remains reserved.")


if __name__ == "__main__":
    main()
