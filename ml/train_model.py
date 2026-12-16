
from pathlib import Path
from time import perf_counter

import pandas as pd

from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import (
    RandomForestClassifier,
    GradientBoostingClassifier
)

from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    average_precision_score
)

from preprocessing import prepare_data


BASE_DIR = Path(__file__).resolve().parent.parent

REPORT_DIR = BASE_DIR / "ml" / "reports"

RANDOM_STATE = 42


def get_models():

    models = {

        "Dummy Classifier": DummyClassifier(
            strategy="most_frequent"
        ),

        "Logistic Regression": Pipeline([
            ("scaler", StandardScaler()),
            ("model", LogisticRegression(
                max_iter=1000,
                random_state=RANDOM_STATE
            ))
        ]),

        "Decision Tree": DecisionTreeClassifier(
            max_depth=6,
            min_samples_leaf=20,
            random_state=RANDOM_STATE
        ),

        "Random Forest": RandomForestClassifier(
            n_estimators=150,
            max_depth=10,
            min_samples_leaf=5,
            random_state=RANDOM_STATE,
            n_jobs=2
        ),

        "Gradient Boosting": GradientBoostingClassifier(
            n_estimators=100,
            learning_rate=0.1,
            max_depth=3,
            random_state=RANDOM_STATE
        )
    }

    return models


def evaluate_model(model, X, y):

    predictions = model.predict(X)

    probabilities = model.predict_proba(X)[:, 1]

    metrics = {
        "accuracy": accuracy_score(y, predictions),

        "precision": precision_score(
            y, predictions, zero_division=0
        ),

        "recall": recall_score(
            y, predictions, zero_division=0
        ),

        "f1_score": f1_score(
            y, predictions, zero_division=0
        ),

        "roc_auc": roc_auc_score(
            y, probabilities
        ),

        "average_precision": average_precision_score(
            y, probabilities
        )
    }

    return metrics


def main():

    REPORT_DIR.mkdir(parents=True, exist_ok=True)

    (
        X_train,
        X_val,
        X_test,
        y_train,
        y_val,
        y_test
    ) = prepare_data()

    models = get_models()

    results = []

    print("\nPREDICTIVE MAINTENANCE MODEL TRAINING")
    print("=" * 60)

    print(f"Training observations: {len(X_train)}")
    print(f"Validation observations: {len(X_val)}")
    print(f"Number of features: {X_train.shape[1]}")

    for model_name, model in models.items():

        print(f"\nTraining: {model_name}")
        print("-" * 50)

        start_time = perf_counter()

        model.fit(X_train, y_train)

        training_time = perf_counter() - start_time

        train_metrics = evaluate_model(
            model, X_train, y_train
        )

        val_metrics = evaluate_model(
            model, X_val, y_val
        )

        result = {
            "model": model_name,
            "training_time_seconds": training_time
        }

        for metric, value in train_metrics.items():

            result[f"train_{metric}"] = value

        for metric, value in val_metrics.items():

            result[f"val_{metric}"] = value

        results.append(result)

        print(f"Training time: {training_time:.2f}s")

        print("\nValidation metrics:")

        for metric, value in val_metrics.items():

            print(f"{metric}: {value:.4f}")

        print(
            f"Training F1-score: "
            f"{train_metrics['f1_score']:.4f}"
        )

    results_df = pd.DataFrame(results)

    results_df = results_df.sort_values(
        by="val_f1_score",
        ascending=False
    ).reset_index(drop=True)

    display_columns = [
        "model",
        "val_accuracy",
        "val_precision",
        "val_recall",
        "val_f1_score",
        "val_roc_auc",
        "val_average_precision",
        "training_time_seconds"
    ]

    print("\nMODEL COMPARISON")
    print("=" * 100)

    print(
        results_df[display_columns]
        .round(4)
        .to_string(index=False)
    )

    best_model = results_df.iloc[0]

    print("\nBEST VALIDATION MODEL")
    print("=" * 50)

    print(f"Model: {best_model['model']}")

    print(
        f"Validation F1-score: "
        f"{best_model['val_f1_score']:.4f}"
    )

    output_path = REPORT_DIR / "model_comparison.csv"

    results_df.to_csv(output_path, index=False)

    print(f"\nResults saved to: {output_path}")

    print("\nModel training completed successfully.")

    print("Test dataset reserved for final evaluation.")


if __name__ == "__main__":
    main()
