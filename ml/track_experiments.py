
from pathlib import Path
from time import perf_counter
import hashlib

import pandas as pd
import mlflow

from sklearn.metrics import (
    roc_auc_score,
    average_precision_score,
    confusion_matrix
)

from preprocessing import (
    prepare_data,
    DATA_PATH,
    FEATURES,
    RANDOM_STATE
)

from train_model import (
    get_models,
    evaluate_model
)

from evaluate_model import calculate_metrics


BASE_DIR = Path(__file__).resolve().parent.parent

REPORT_DIR = BASE_DIR / "ml" / "reports"

TRACKING_DIR = BASE_DIR / "mlflow_tracking"

DB_PATH = TRACKING_DIR / "mlflow.db"

ARTIFACT_DIR = TRACKING_DIR / "artifacts"

EXPERIMENT_NAME = "Truck Predictive Maintenance"


def configure_mlflow():

    TRACKING_DIR.mkdir(
        parents=True, exist_ok=True
    )

    ARTIFACT_DIR.mkdir(
        parents=True, exist_ok=True
    )

    tracking_uri = f"sqlite:///{DB_PATH}"

    mlflow.set_tracking_uri(tracking_uri)

    experiment = mlflow.get_experiment_by_name(
        EXPERIMENT_NAME
    )

    if experiment is None:

        mlflow.create_experiment(
            name=EXPERIMENT_NAME,
            artifact_location=ARTIFACT_DIR.as_uri()
        )

    mlflow.set_experiment(EXPERIMENT_NAME)

    print(f"Tracking URI: {tracking_uri}")
    print(f"Experiment: {EXPERIMENT_NAME}")


def log_dataset_information(
    X_train, X_val, X_test
):

    dataset_hash = hashlib.sha256(
        DATA_PATH.read_bytes()
    ).hexdigest()

    mlflow.log_params({
        "dataset": DATA_PATH.name,
        "dataset_sha256": dataset_hash,
        "synthetic_data": True,
        "training_rows": len(X_train),
        "validation_rows": len(X_val),
        "test_rows": len(X_test),
        "number_of_features": len(FEATURES),
        "random_state": RANDOM_STATE
    })

    mlflow.log_dict(
        {"features": FEATURES},
        "metadata/features.json"
    )


def log_model_parameters(model):

    parameters = model.get_params(deep=True)

    simple_parameters = {}

    for key, value in parameters.items():

        if isinstance(
            value, (str, int, float, bool)
        ) or value is None:

            simple_parameters[f"model_{key}"] = str(value)

    mlflow.log_params(simple_parameters)


def log_baseline_runs(
    X_train, X_val, X_test,
    y_train, y_val
):

    models = get_models()

    for model_name, model in models.items():

        run_name = f"{model_name} - Baseline"

        print(f"\nStarting run: {run_name}")

        with mlflow.start_run(
            run_name=run_name
        ) as run:

            mlflow.set_tags({
                "model_name": model_name,
                "experiment_stage": "baseline",
                "project_version": "V11"
            })

            log_dataset_information(
                X_train, X_val, X_test
            )

            log_model_parameters(model)

            mlflow.log_param(
                "classification_threshold", 0.50
            )

            start_time = perf_counter()

            model.fit(X_train, y_train)

            training_time = (
                perf_counter() - start_time
            )

            train_metrics = evaluate_model(
                model, X_train, y_train
            )

            val_metrics = evaluate_model(
                model, X_val, y_val
            )

            mlflow.log_metrics({
                f"train_{key}": float(value)
                for key, value in train_metrics.items()
            })

            mlflow.log_metrics({
                f"val_{key}": float(value)
                for key, value in val_metrics.items()
            })

            mlflow.log_metric(
                "training_time_seconds",
                training_time
            )

            predictions = model.predict(X_val)

            matrix = confusion_matrix(
                y_val, predictions,
                labels=[0, 1]
            )

            tn, fp, fn, tp = matrix.ravel()

            mlflow.log_metrics({
                "true_negatives": int(tn),
                "false_positives": int(fp),
                "false_negatives": int(fn),
                "true_positives": int(tp)
            })

            print(f"Run ID: {run.info.run_id}")

            print(
                f"Validation F1: "
                f"{val_metrics['f1_score']:.4f}"
            )


def log_optimized_run(
    X_train, X_val, X_test,
    y_train, y_val
):

    threshold_results = pd.read_csv(
        REPORT_DIR / "threshold_comparison.csv"
    )

    best_result = threshold_results.sort_values(
        ["f1_score", "recall", "threshold"],
        ascending=[False, False, True]
    ).iloc[0]

    threshold = float(
        best_result["threshold"]
    )

    model = get_models()["Logistic Regression"]

    with mlflow.start_run(
        run_name="Logistic Regression - Optimized"
    ) as run:

        mlflow.set_tags({
            "model_name": "Logistic Regression",
            "experiment_stage": "threshold_optimization",
            "project_version": "V11"
        })

        log_dataset_information(
            X_train, X_val, X_test
        )

        log_model_parameters(model)

        mlflow.log_param(
            "classification_threshold",
            threshold
        )

        mlflow.log_param(
            "selection_metric",
            "validation_f1_score"
        )

        start_time = perf_counter()

        model.fit(X_train, y_train)

        training_time = (
            perf_counter() - start_time
        )

        train_probabilities = model.predict_proba(
            X_train
        )[:, 1]

        val_probabilities = model.predict_proba(
            X_val
        )[:, 1]

        for name, y, probabilities in [
            ("train", y_train, train_probabilities),
            ("val", y_val, val_probabilities)
        ]:

            metrics = calculate_metrics(
                y, probabilities, threshold
            )

            metrics.pop("threshold")

            metrics["roc_auc"] = roc_auc_score(
                y, probabilities
            )

            metrics["average_precision"] = (
                average_precision_score(
                    y, probabilities
                )
            )

            mlflow.log_metrics({
                f"{name}_{key}": float(value)
                for key, value in metrics.items()
            })

        mlflow.log_metric(
            "training_time_seconds",
            training_time
        )

        predictions = (
            val_probabilities >= threshold
        ).astype(int)

        tn, fp, fn, tp = confusion_matrix(
            y_val, predictions,
            labels=[0, 1]
        ).ravel()

        mlflow.log_metrics({
            "true_negatives": int(tn),
            "false_positives": int(fp),
            "false_negatives": int(fn),
            "true_positives": int(tp)
        })

        artifact_names = [
            "model_comparison.csv",
            "threshold_comparison.csv",
            "07_threshold_optimization.png",
            "08_confusion_matrices.png",
            "09_roc_curve.png",
            "10_precision_recall_curve.png"
        ]

        for filename in artifact_names:

            path = REPORT_DIR / filename

            if path.exists():

                mlflow.log_artifact(
                    str(path),
                    artifact_path="evaluation"
                )

        print("\nOptimized experiment recorded.")
        print(f"Run ID: {run.info.run_id}")
        print(f"Selected threshold: {threshold:.2f}")


def main():

    configure_mlflow()

    (
        X_train,
        X_val,
        X_test,
        y_train,
        y_val,
        y_test
    ) = prepare_data()

    log_baseline_runs(
        X_train, X_val, X_test,
        y_train, y_val
    )

    log_optimized_run(
        X_train, X_val, X_test,
        y_train, y_val
    )

    print("\nMLflow experiment tracking completed.")
    print("Six runs recorded.")
    print("Test dataset remains reserved.")


if __name__ == "__main__":
    main()
