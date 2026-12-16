
from pathlib import Path

import numpy as np
import pandas as pd


BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"
OUTPUT_PATH = DATA_DIR / "truck_sensor_data.csv"

RANDOM_STATE = 42
N_SAMPLES = 10000


def generate_dataset():

    rng = np.random.default_rng(RANDOM_STATE)

    # Generate synthetic vehicle characteristics

    vehicle_age = rng.integers(1, 16, N_SAMPLES)

    odometer_km = np.clip(
        vehicle_age * rng.normal(65000, 15000, N_SAMPLES),
        10000,
        1500000
    )

    engine_temperature = np.clip(
        rng.normal(90, 12, N_SAMPLES), 65, 135
    )

    oil_pressure = np.clip(
        rng.normal(350, 80, N_SAMPLES), 100, 600
    )

    coolant_temperature = np.clip(
        engine_temperature + rng.normal(-3, 5, N_SAMPLES),
        60,
        130
    )

    battery_voltage = np.clip(
        rng.normal(24.5, 1.2, N_SAMPLES), 19, 29
    )

    engine_vibration = np.clip(
        rng.normal(4.5, 2, N_SAMPLES), 0.5, 15
    )

    dpf_pressure = np.clip(
        rng.normal(8, 4, N_SAMPLES), 0.5, 30
    )

    fuel_efficiency = np.clip(
        rng.normal(3.8, 0.8, N_SAMPLES), 1.5, 7
    )

    days_since_service = rng.integers(
        1, 366, N_SAMPLES
    )

    recent_fault_count = rng.poisson(
        2, N_SAMPLES
    )

    # Generate a synthetic maintenance risk score

    risk_score = (
        -1.5
        + 0.08 * (vehicle_age - 7)
        + 0.000001 * (odometer_km - 450000)
        + 0.06 * (engine_temperature - 90)
        - 0.008 * (oil_pressure - 350)
        + 0.025 * (coolant_temperature - 87)
        - 0.35 * (battery_voltage - 24.5)
        + 0.35 * (engine_vibration - 4.5)
        + 0.12 * (dpf_pressure - 8)
        - 0.50 * (fuel_efficiency - 3.8)
        + 0.008 * (days_since_service - 180)
        + 0.30 * (recent_fault_count - 2)
        + rng.normal(0, 0.7, N_SAMPLES)
    )

    # Convert risk scores into probabilities

    maintenance_probability = (
        1 / (1 + np.exp(-risk_score))
    )

    # Generate binary maintenance outcomes

    maintenance_required = rng.binomial(
        1, maintenance_probability
    )

    # Create the final dataset

    df = pd.DataFrame({
        "vehicle_age_years": vehicle_age,
        "odometer_km": odometer_km.round().astype(int),
        "engine_temperature_c": engine_temperature.round(2),
        "oil_pressure_kpa": oil_pressure.round(2),
        "coolant_temperature_c": coolant_temperature.round(2),
        "battery_voltage_v": battery_voltage.round(2),
        "engine_vibration_mm_s": engine_vibration.round(2),
        "dpf_pressure_kpa": dpf_pressure.round(2),
        "fuel_efficiency_kmpl": fuel_efficiency.round(2),
        "days_since_service": days_since_service,
        "recent_fault_count": recent_fault_count,
        "maintenance_required_30d": maintenance_required
    })

    return df


if __name__ == "__main__":

    DATA_DIR.mkdir(parents=True, exist_ok=True)

    df = generate_dataset()

    df.to_csv(OUTPUT_PATH, index=False)

    print("\nSynthetic Truck Sensor Dataset")
    print("=" * 50)

    print(f"\nDataset saved to: {OUTPUT_PATH}")
    print(f"Dataset shape: {df.shape}")

    print("\nFirst five observations:")
    print(df.head().to_string(index=False))

    print("\nTarget distribution:")
    print(df["maintenance_required_30d"].value_counts())

    print("\nTarget distribution (%):")
    print(
        df["maintenance_required_30d"]
        .value_counts(normalize=True)
        .mul(100)
        .round(2)
    )

    print("\nMissing values:")
    print(df.isnull().sum())

    print("\nDataset generation completed.")
