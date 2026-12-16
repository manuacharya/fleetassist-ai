
from pydantic import BaseModel, Field, ConfigDict
from typing import Literal


class MaintenancePredictionRequest(BaseModel):

    model_config = ConfigDict(
        extra="forbid",
        allow_inf_nan=False
    )

    vehicle_age_years: int = Field(ge=0)

    odometer_km: float = Field(ge=0)

    engine_temperature_c: float

    oil_pressure_kpa: float = Field(ge=0)

    coolant_temperature_c: float

    battery_voltage_v: float = Field(ge=0)

    engine_vibration_mm_s: float = Field(ge=0)

    dpf_pressure_kpa: float = Field(ge=0)

    fuel_efficiency_kmpl: float = Field(gt=0)

    days_since_service: int = Field(ge=0)

    recent_fault_count: int = Field(ge=0)


class MaintenancePredictionResponse(BaseModel):

    maintenance_required_30d: Literal[0, 1]

    maintenance_probability: float = Field(
        ge=0, le=1
    )

    maintenance_probability_pct: float = Field(
        ge=0, le=100
    )

    classification_threshold: float = Field(
        ge=0, le=1
    )

    prediction_label: Literal[
        "Required", "Not Required"
    ]

    model_name: str

    synthetic_model: bool

    disclaimer: str
