
from pathlib import Path

import numpy as np
import pandas as pd

from sklearn.model_selection import train_test_split


BASE_DIR = Path(__file__).resolve().parent.parent

DATA_PATH = BASE_DIR / "data" / "truck_sensor_data.csv"

TARGET = "maintenance_required_30d"

RANDOM_STATE = 42

FEATURES = [
    "vehicle_age_years",
    "odometer_km",
    "engine_temperature_c",
    "oil_pressure_kpa",
    "coolant_temperature_c",
    "battery_voltage_v",
    "engine_vibration_mm_s",
    "dpf_pressure_kpa",
    "fuel_efficiency_kmpl",
    "days_since_service",
    "recent_fault_count"
]


def load_dataset():

    df = pd.read_csv(DATA_PATH)

    expected_columns = FEATURES + [TARGET]

    missing_columns = [
        column for column in expected_columns
        if column not in df.columns
    ]

    if missing_columns:
        raise ValueError(
            f"Missing columns: {missing_columns}"
        )

    df = df[expected_columns].copy()

    if df.isnull().any().any():
        raise ValueError(
            "Dataset contains missing values."
        )

    if not all(
        pd.api.types.is_numeric_dtype(df[column])
        for column in expected_columns
    ):
        raise ValueError(
            "All columns must be numeric."
        )

    if not np.isfinite(df.to_numpy(dtype=float)).all():
        raise ValueError(
            "Dataset contains infinite values."
        )

    if set(df[TARGET].unique()) != {0, 1}:
        raise ValueError(
            "Target must contain both binary classes."
        )

    return df


def prepare_data():

    df = load_dataset()

    X = df[FEATURES]
    y = df[TARGET]

    # First split: 70% training, 30% temporary

    X_train, X_temp, y_train, y_temp = train_test_split(
        X,
        y,
        test_size=0.30,
        random_state=RANDOM_STATE,
        stratify=y
    )

    # Second split: 15% validation, 15% testing

    X_val, X_test, y_val, y_test = train_test_split(
        X_temp,
        y_temp,
        test_size=0.50,
        random_state=RANDOM_STATE,
        stratify=y_temp
    )

    return (
        X_train,
        X_val,
        X_test,
        y_train,
        y_val,
        y_test
    )


def print_split_summary(name, X, y):

    print(f"\n{name.upper()} DATASET")
    print("-" * 40)

    print(f"Feature shape: {X.shape}")
    print(f"Target shape: {y.shape}")

    print("\nClass distribution:")
    print(y.value_counts().sort_index())

    print("\nClass percentages:")
    print(
        y.value_counts(normalize=True)
        .sort_index()
        .mul(100)
        .round(2)
    )


if __name__ == "__main__":

    (
        X_train,
        X_val,
        X_test,
        y_train,
        y_val,
        y_test
    ) = prepare_data()

    print_split_summary(
        "Training", X_train, y_train
    )

    print_split_summary(
        "Validation", X_val, y_val
    )

    print_split_summary(
        "Testing", X_test, y_test
    )

    # Verify that the splits do not overlap

    train_indices = set(X_train.index)
    val_indices = set(X_val.index)
    test_indices = set(X_test.index)

    assert train_indices.isdisjoint(val_indices)
    assert train_indices.isdisjoint(test_indices)
    assert val_indices.isdisjoint(test_indices)

    assert (
        len(X_train) + len(X_val) + len(X_test)
        == len(load_dataset())
    )

    print("\nDataset split verification passed.")
    print("No overlapping row indices between datasets.")
    print("Preprocessing completed successfully.")
