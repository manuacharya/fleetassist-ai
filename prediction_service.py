
from pathlib import Path
from functools import lru_cache
import math

import joblib
import pandas as pd


BASE_DIR = Path(__file__).resolve().parent

MODEL_PATH = (
    BASE_DIR
    / "ml"
    / "models"
    / "maintenance_model.joblib"
)


@lru_cache(maxsize=1)
def load_model():

    if not MODEL_PATH.exists():

        raise FileNotFoundError(
            "Trained maintenance model not found. "
            "Run ml/save_model.py first."
        )

    bundle = joblib.load(MODEL_PATH)

    return bundle


def predict_maintenance(sensor_data: dict):

    bundle = load_model()

    model = bundle["model"]

    threshold = float(bundle["threshold"])

    features = bundle["features"]

    missing_features = [
        feature
        for feature in features
        if feature not in sensor_data
    ]

    if missing_features:

        raise ValueError(
            f"Missing features: {missing_features}"
        )

    values = {
        feature: float(sensor_data[feature])
        for feature in features
    }

    if not all(
        math.isfinite(value)
        for value in values.values()
    ):

        raise ValueError(
            "Sensor readings must be finite numbers."
        )

    input_data = pd.DataFrame(
        [values],
        columns=features
    )

    probability = float(
        model.predict_proba(input_data)[0, 1]
    )

    prediction = int(
        probability >= threshold
    )

    return {
        "maintenance_required_30d": prediction,

        "maintenance_probability": round(
            probability, 6
        ),

        "maintenance_probability_pct": round(
            probability * 100, 2
        ),

        "classification_threshold": threshold,

        "prediction_label": (
            "Required"
            if prediction == 1
            else "Not Required"
        ),

        "model_name": "Logistic Regression",

        "synthetic_model": True,

        "disclaimer": (
            "Educational prediction based on "
            "synthetic training data. Not a "
            "substitute for professional inspection."
        )
    }
