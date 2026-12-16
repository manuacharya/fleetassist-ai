
from pathlib import Path

import pandas as pd
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import seaborn as sns


BASE_DIR = Path(__file__).resolve().parent.parent

DATA_PATH = BASE_DIR / "data" / "truck_sensor_data.csv"

OUTPUT_DIR = BASE_DIR / "ml" / "reports"

TARGET = "maintenance_required_30d"

sns.set_theme(style="whitegrid")


def save_chart(filename):

    plt.tight_layout()

    plt.savefig(
        OUTPUT_DIR / filename,
        dpi=150,
        bbox_inches="tight"
    )

    plt.close()

    print(f"Chart saved: {filename}")


def main():

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(DATA_PATH)

    features = df.columns.drop(TARGET)

    # 1. Basic data inspection

    print("\nDATASET OVERVIEW")
    print("=" * 60)

    print(f"Shape: {df.shape}")
    print(f"Duplicate rows: {df.duplicated().sum()}")

    print("\nData types:")
    print(df.dtypes)

    print("\nMissing values:")
    print(df.isnull().sum())

    print("\nDescriptive statistics:")
    print(df.describe().round(2).T)

    # 2. Target distribution

    print("\nTARGET DISTRIBUTION")
    print(df[TARGET].value_counts())

    print("\nTarget percentages:")
    print(
        df[TARGET]
        .value_counts(normalize=True)
        .mul(100)
        .round(2)
    )

    plt.figure(figsize=(7, 5))

    ax = sns.countplot(
        data=df,
        x=TARGET
    )

    ax.bar_label(ax.containers[0])

    plt.xticks(
        [0, 1],
        ["Not Required", "Required"]
    )

    plt.title("Maintenance Requirement Distribution")
    plt.xlabel("Maintenance within 30 days")
    plt.ylabel("Number of observations")

    save_chart("01_target_distribution.png")

    # 3. Feature distributions

    df[features].hist(
        figsize=(16, 12),
        bins=30,
        edgecolor="black"
    )

    plt.suptitle("Truck Sensor Feature Distributions")

    save_chart("02_feature_distributions.png")

    # 4. Correlation heatmap

    correlation = df.corr()

    plt.figure(figsize=(15, 11))

    sns.heatmap(
        correlation,
        annot=True,
        fmt=".2f",
        cmap="coolwarm",
        center=0
    )

    plt.title("Feature Correlation Heatmap")

    save_chart("03_correlation_heatmap.png")

    # 5. Correlation with target

    target_correlation = (
        correlation[TARGET]
        .drop(TARGET)
        .sort_values()
    )

    print("\nFEATURE CORRELATION WITH TARGET")
    print(target_correlation.round(4))

    plt.figure(figsize=(10, 7))

    target_correlation.plot(kind="barh")

    plt.axvline(0, color="black")

    plt.title("Feature Correlation with Maintenance")
    plt.xlabel("Pearson Correlation")

    save_chart("04_target_correlation.png")

    # 6. Boxplots by maintenance outcome

    selected_features = [
        "engine_temperature_c",
        "oil_pressure_kpa",
        "engine_vibration_mm_s",
        "dpf_pressure_kpa",
        "days_since_service",
        "fuel_efficiency_kmpl"
    ]

    fig, axes = plt.subplots(
        2, 3, figsize=(16, 10)
    )

    for feature, ax in zip(
        selected_features,
        axes.flatten()
    ):

        sns.boxplot(
            data=df,
            x=TARGET,
            y=feature,
            ax=ax
        )

        ax.set_title(feature.replace("_", " ").title())

        ax.set_xticks([0, 1])

        ax.set_xticklabels(
            ["Not Required", "Required"]
        )

        ax.set_xlabel("")

    fig.suptitle("Sensor Readings by Maintenance Outcome")

    save_chart("05_feature_boxplots.png")

    # 7. Maintenance rate by vehicle age

    age_analysis = (
        df.groupby("vehicle_age_years")[TARGET]
        .agg(["count", "mean"])
        .reset_index()
    )

    age_analysis["maintenance_rate_pct"] = (
        age_analysis["mean"] * 100
    )

    print("\nMAINTENANCE RATE BY VEHICLE AGE")

    print(
        age_analysis[
            [
                "vehicle_age_years",
                "count",
                "maintenance_rate_pct"
            ]
        ].round(2).to_string(index=False)
    )

    plt.figure(figsize=(10, 5))

    sns.lineplot(
        data=age_analysis,
        x="vehicle_age_years",
        y="maintenance_rate_pct",
        marker="o"
    )

    plt.title("Maintenance Rate by Vehicle Age")
    plt.xlabel("Vehicle Age (Years)")
    plt.ylabel("Maintenance Rate (%)")

    save_chart("06_maintenance_by_age.png")

    # 8. Export statistical summaries

    df.describe().T.to_csv(
        OUTPUT_DIR / "descriptive_statistics.csv"
    )

    correlation.to_csv(
        OUTPUT_DIR / "correlation_matrix.csv"
    )

    age_analysis.to_csv(
        OUTPUT_DIR / "maintenance_by_age.csv",
        index=False
    )

    print("\nEDA completed successfully.")

    print(f"Reports saved to: {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
