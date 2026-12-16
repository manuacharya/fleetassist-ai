
from pathlib import Path
from datetime import datetime, timezone
import hashlib
import json

import joblib
import pandas as pd
import numpy as np
import sklearn

import mlflow
import mlflow.sklearn

from mlflow.models import infer_signature

import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.metrics import (
    confusion_matrix,
    classification_report,
    roc_auc_score,
    average_precision_score
)

from preprocessing import (
    prepare_data,
    FEATURES,
    DATA_PATH,
    RANDOM_STATE
)

from train_model import get_models

from evaluate_model import calculate_metrics

from track_experiments import configure_mlflow


BASE_DIR = Path(__file__).resolve().parent.parent

MODEL_DIR = BASE_DIR / "ml" / "models"

REPORT_DIR = BASE_DIR / "ml" / "reports"

MODEL_PATH = MODEL_DIR / "maintenance_model.joblib"

METADATA_PATH = MODEL_DIR / "model_metadata.json"

MODEL_NAME = "Logistic Regression"

REGISTERED_MODEL_NAME = "TruckMaintenanceClassifier"

THRESHOLD = 0.32


def main():

    MODEL_DIR.mkdir(
        parents=True, exist_ok=True
    )

    REPORT_DIR.mkdir(
        parents=True, exist_ok=True
    )

    configure_mlflow()

    (
        X_train,
        X_val,
        X_test,
        y_train,
        y_val,
        y_test
    ) = prepare_data()

    model = get_models()[MODEL_NAME]

    # Train using only the training dataset

    model.fit(X_train, y_train)

    # Final evaluation on reserved test data

    probabilities = model.predict_proba(
        X_test
    )[:, 1]

    predictions = (
        probabilities >= THRESHOLD
    ).astype(int)

    metrics = calculate_metrics(
        y_test,
        probabilities,
        THRESHOLD
    )

    metrics["roc_auc"] = roc_auc_score(
        y_test, probabilities
    )

    metrics["average_precision"] = (
        average_precision_score(
            y_test, probabilities
        )
    )

    print("\nFINAL TEST EVALUATION")
    print("=" * 60)

    for key, value in metrics.items():

        print(f"{key}: {value:.4f}")

    print("\nCLASSIFICATION REPORT")

    print(
        classification_report(
            y_test,
            predictions,
            target_names=[
                "Not Required",
                "Required"
            ],
            zero_division=0
        )
    )

    # Confusion matrix

    matrix = confusion_matrix(
        y_test,
        predictions,
        labels=[0, 1]
    )

    tn, fp, fn, tp = matrix.ravel()

    print("\nCONFUSION MATRIX")
    print(matrix)

    metrics.update({
        "true_negatives": int(tn),
        "false_positives": int(fp),
        "false_negatives": int(fn),
        "true_positives": int(tp)
    })

    plt.figure(figsize=(7, 6))

    sns.heatmap(
        matrix,
        annot=True,
        fmt="d",
        cmap="Blues",
        cbar=False,
        xticklabels=[
            "Not Required",
            "Required"
        ],
        yticklabels=[
            "Not Required",
            "Required"
        ]
    )

    plt.title("Final Test Confusion Matrix")
    plt.xlabel("Predicted")
    plt.ylabel("Actual")
    plt.tight_layout()

    plt.savefig(
        REPORT_DIR / "11_test_confusion_matrix.png",
        dpi=150
    )

    plt.close()

    # Save test predictions for future BI analysis

    test_results = X_test.copy()

    test_results["actual_maintenance_required"] = (
        y_test
    )

    test_results["predicted_probability"] = (
        probabilities
    )

    test_results["predicted_maintenance_required"] = (
        predictions
    )

    test_results["classification_threshold"] = (
        THRESHOLD
    )

    test_results["correct_prediction"] = (
        predictions == y_test.to_numpy()
    ).astype(int)

    test_results.to_csv(
        REPORT_DIR / "test_predictions.csv",
        index=False
    )

    pd.DataFrame([metrics]).to_csv(
        REPORT_DIR / "test_metrics.csv",
        index=False
    )

    # Save model and classification threshold together

    model_bundle = {
        "model": model,
        "threshold": THRESHOLD,
        "features": FEATURES
    }

    joblib.dump(
        model_bundle,
        MODEL_PATH
    )

    print(f"\nModel saved: {MODEL_PATH}")

    # Log final model in MLflow

    with mlflow.start_run(
        run_name="Logistic Regression - Final Model"
    ) as run:

        mlflow.set_tags({
            "model_name": MODEL_NAME,
            "experiment_stage": "final_test",
            "project_version": "V11",
            "synthetic_data": "true"
        })

        mlflow.log_params({
            "classification_threshold": THRESHOLD,
            "random_state": RANDOM_STATE,
            "training_rows": len(X_train),
            "validation_rows": len(X_val),
            "test_rows": len(X_test),
            "number_of_features": len(FEATURES),
            "dataset_sha256": hashlib.sha256(
                DATA_PATH.read_bytes()
            ).hexdigest()
        })

        mlflow.log_metrics({
            f"test_{key}": float(value)
            for key, value in metrics.items()
            if key != "threshold"
        })

        input_example = X_train.head(5)

        signature = infer_signature(
            input_example,
            model.predict_proba(input_example)
        )

        model_info = mlflow.sklearn.log_model(
            sk_model=model,
            name="maintenance_model",
            signature=signature,
            input_example=input_example,
            pyfunc_predict_fn="predict_proba",
            registered_model_name=REGISTERED_MODEL_NAME
        )

        metadata = {
            "model_name": MODEL_NAME,
            "registered_model_name": (
                REGISTERED_MODEL_NAME
            ),
            "model_uri": model_info.model_uri,
            "mlflow_run_id": run.info.run_id,
            "classification_threshold": THRESHOLD,
            "features": FEATURES,
            "target": "maintenance_required_30d",
            "synthetic_data": True,
            "random_state": RANDOM_STATE,
            "training_rows": len(X_train),
            "validation_rows": len(X_val),
            "test_rows": len(X_test),
            "sklearn_version": sklearn.__version__,
            "created_at": datetime.now(
                timezone.utc
            ).isoformat(),
            "test_metrics": {
                key: float(value)
                for key, value in metrics.items()
            }
        }

        METADATA_PATH.write_text(
            json.dumps(metadata, indent=4),
            encoding="utf-8"
        )

        mlflow.log_artifact(
            str(METADATA_PATH),
            artifact_path="metadata"
        )

        for filename in [
            "test_metrics.csv",
            "test_predictions.csv",
            "11_test_confusion_matrix.png"
        ]:

            mlflow.log_artifact(
                str(REPORT_DIR / filename),
                artifact_path="evaluation"
            )

        print("\nMLFLOW MODEL REGISTERED")
        print(f"Run ID: {run.info.run_id}")
        print(f"Model URI: {model_info.model_uri}")

    # Verify that the saved model loads correctly

    loaded_bundle = joblib.load(MODEL_PATH)

    loaded_model = loaded_bundle["model"]

    loaded_probabilities = (
        loaded_model.predict_proba(X_test)[:, 1]
    )

    np.testing.assert_allclose(
        probabilities,
        loaded_probabilities
    )

    assert loaded_bundle["threshold"] == THRESHOLD

    assert loaded_bundle["features"] == FEATURES

    print("\nMODEL PERSISTENCE VERIFICATION PASSED")

    print(
        "Saved model produces identical probabilities."
    )

    print(f"Metadata saved: {METADATA_PATH}")

    print("\nFinal model evaluation completed.")


if __name__ == "__main__":
    main()
