"""
Soil Water Balance Engine.

A simplified daily root-zone water balance model
for the Smart Irrigation Simulator.

All agricultural defaults are prototype assumptions.
"""

from dataclasses import dataclass
from math import isfinite

from config.settings import (
    DEFAULT_ROOT_DEPTH_MM,
    DEFAULT_FIELD_CAPACITY_PCT,
    DEFAULT_IRRIGATION_EFFICIENCY,
    DEFAULT_RAINFALL_EFFICIENCY,
    DEFAULT_EVAPOTRANSPIRATION_MM
)


@dataclass
class WaterBalanceResult:

    soil_moisture_before_pct: float
    soil_moisture_after_pct: float

    initial_storage_mm: float
    final_storage_mm: float

    rainfall_mm: float
    effective_rainfall_mm: float
    rainfall_loss_mm: float

    irrigation_l: float
    irrigation_mm: float
    effective_irrigation_mm: float
    irrigation_loss_mm: float

    evapotranspiration_mm: float
    unmet_evapotranspiration_mm: float

    drainage_mm: float

    moisture_change_pct: float


class SoilWaterBalance:

    def __init__(
        self,
        root_depth_mm=DEFAULT_ROOT_DEPTH_MM,
        field_capacity_pct=DEFAULT_FIELD_CAPACITY_PCT,
        irrigation_efficiency=DEFAULT_IRRIGATION_EFFICIENCY,
        rainfall_efficiency=DEFAULT_RAINFALL_EFFICIENCY
    ):

        values = [
            root_depth_mm,
            field_capacity_pct,
            irrigation_efficiency,
            rainfall_efficiency
        ]

        if not all(isfinite(v) for v in values):
            raise ValueError(
                "All model parameters must be finite."
            )

        if root_depth_mm <= 0:
            raise ValueError(
                "Root depth must be positive."
            )

        if not 0 < field_capacity_pct <= 100:
            raise ValueError(
                "Invalid field capacity."
            )

        if not 0 <= irrigation_efficiency <= 1:
            raise ValueError(
                "Invalid irrigation efficiency."
            )

        if not 0 <= rainfall_efficiency <= 1:
            raise ValueError(
                "Invalid rainfall efficiency."
            )

        self.root_depth_mm = root_depth_mm
        self.field_capacity_pct = field_capacity_pct
        self.irrigation_efficiency = irrigation_efficiency
        self.rainfall_efficiency = rainfall_efficiency

    def moisture_to_storage(self, moisture_pct):

        if not isfinite(moisture_pct):
            raise ValueError(
                "Soil moisture must be finite."
            )

        if not 0 <= moisture_pct <= 100:
            raise ValueError(
                "Soil moisture must be between 0 and 100."
            )

        return (
            moisture_pct / 100
        ) * self.root_depth_mm

    def storage_to_moisture(self, storage_mm):

        if not isfinite(storage_mm):
            raise ValueError(
                "Water storage must be finite."
            )

        if not 0 <= storage_mm <= self.root_depth_mm:
            raise ValueError(
                "Invalid soil water storage."
            )

        return (
            storage_mm / self.root_depth_mm
        ) * 100

    def calculate(
        self,
        soil_moisture_pct,
        rainfall_mm,
        irrigation_l,
        plot_area_m2,
        evapotranspiration_mm=DEFAULT_EVAPOTRANSPIRATION_MM
    ):

        values = [
            soil_moisture_pct,
            rainfall_mm,
            irrigation_l,
            plot_area_m2,
            evapotranspiration_mm
        ]

        if not all(isfinite(v) for v in values):
            raise ValueError(
                "All inputs must be finite."
            )

        if plot_area_m2 <= 0:
            raise ValueError(
                "Plot area must be positive."
            )

        if rainfall_mm < 0:
            raise ValueError(
                "Rainfall cannot be negative."
            )

        if irrigation_l < 0:
            raise ValueError(
                "Irrigation cannot be negative."
            )

        if evapotranspiration_mm < 0:
            raise ValueError(
                "Evapotranspiration cannot be negative."
            )

        # 1. Initial soil water storage
        initial_storage = self.moisture_to_storage(
            soil_moisture_pct
        )

        # 2. Effective rainfall
        effective_rainfall = (
            rainfall_mm * self.rainfall_efficiency
        )

        rainfall_loss = (
            rainfall_mm - effective_rainfall
        )

        # 3. Convert irrigation volume to depth
        irrigation_mm = irrigation_l / plot_area_m2

        effective_irrigation = (
            irrigation_mm * self.irrigation_efficiency
        )

        irrigation_loss = (
            irrigation_mm - effective_irrigation
        )

        # 4. Total water available in soil
        available_storage = (
            initial_storage
            + effective_rainfall
            + effective_irrigation
        )

        # 5. Actual evapotranspiration
        actual_et = min(
            evapotranspiration_mm,
            available_storage
        )

        unmet_et = (
            evapotranspiration_mm - actual_et
        )

        storage_after_et = (
            available_storage - actual_et
        )

        # 6. Maximum retained water storage
        maximum_storage = self.moisture_to_storage(
            self.field_capacity_pct
        )

        # 7. Excess water drainage
        drainage = max(
            0.0,
            storage_after_et - maximum_storage
        )

        # 8. Final soil water storage
        final_storage = max(
            0.0,
            storage_after_et - drainage
        )

        # 9. Final soil moisture
        final_moisture = self.storage_to_moisture(
            final_storage
        )

        # 10. Moisture change in percentage points
        moisture_change = (
            final_moisture - soil_moisture_pct
        )

        return WaterBalanceResult(
            soil_moisture_before_pct=soil_moisture_pct,
            soil_moisture_after_pct=final_moisture,

            initial_storage_mm=initial_storage,
            final_storage_mm=final_storage,

            rainfall_mm=rainfall_mm,
            effective_rainfall_mm=effective_rainfall,
            rainfall_loss_mm=rainfall_loss,

            irrigation_l=irrigation_l,
            irrigation_mm=irrigation_mm,
            effective_irrigation_mm=effective_irrigation,
            irrigation_loss_mm=irrigation_loss,

            evapotranspiration_mm=actual_et,
            unmet_evapotranspiration_mm=unmet_et,

            drainage_mm=drainage,

            moisture_change_pct=moisture_change
        )