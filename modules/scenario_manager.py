"""
Land Scenario Manager.

Responsibilities:
- Select farming scenarios.
- Customise land area and water supply.
- Manage crop zones.
- Validate total cultivated area.
- Connect scenarios to the simulation engine.
"""

from math import isfinite, fsum

from config.scenario_config import get_scenario_config

from config.settings import (
    SUPPORTED_CROPS,
    DEFAULT_SOIL_MOISTURE_PCT,
    DEFAULT_RAINFALL_MM,
    DEFAULT_TEMPERATURE_C,
    DEFAULT_HUMIDITY_PCT
)

from modules.contracts import CropPlot
from modules.simulator import EnvironmentalSimulator


class ScenarioManager:

    def __init__(
        self,
        scenario_id,
        total_area_m2=None,
        available_water_l=None
    ):

        config = get_scenario_config(scenario_id)

        self.scenario_id = scenario_id
        self.scenario_name = config["name"]
        self.description = config["description"]

        if total_area_m2 is None:
            total_area_m2 = config["default_area_m2"]

        if available_water_l is None:
            available_water_l = config["default_water_l"]

        if not isfinite(total_area_m2):
            raise ValueError("Land area must be finite.")

        if total_area_m2 <= 0:
            raise ValueError("Land area must be positive.")

        if not isfinite(available_water_l):
            raise ValueError("Water supply must be finite.")

        if available_water_l < 0:
            raise ValueError("Water supply cannot be negative.")

        self.total_area_m2 = float(total_area_m2)
        self.available_water_l = float(available_water_l)
        self.default_zones = config["default_zones"]

        self.simulator = EnvironmentalSimulator(
            available_water_l=self.available_water_l
        )

    def get_used_area(self):

        return fsum(
            plot.plot_area_m2
            for plot in self.simulator.get_all_plots()
        )

    def get_remaining_area(self):

        return max(
            0.0,
            self.total_area_m2 - self.get_used_area()
        )

    def add_crop_zone(
        self,
        plot_id,
        crop_type,
        plot_area_m2,
        soil_moisture_pct=DEFAULT_SOIL_MOISTURE_PCT,
        rainfall_mm=DEFAULT_RAINFALL_MM,
        temperature_c=DEFAULT_TEMPERATURE_C,
        humidity_pct=DEFAULT_HUMIDITY_PCT
    ):

        plot = CropPlot(
            plot_id=plot_id,
            crop_type=crop_type,
            plot_area_m2=plot_area_m2,
            soil_moisture_pct=soil_moisture_pct,
            rainfall_mm=rainfall_mm,
            temperature_c=temperature_c,
            humidity_pct=humidity_pct
        )

        self.simulator.validate_plot(plot)

        if plot_area_m2 > self.get_remaining_area() + 1e-9:
            raise ValueError(
                "Crop zone exceeds remaining land area."
            )

        self.simulator.add_plot(plot)

        return plot

    def remove_crop_zone(self, plot_id):

        self.simulator.remove_plot(plot_id)

    def get_crop_zones(self):

        return self.simulator.get_all_plots()

    def create_equal_zones(self, crop_types):

        if not crop_types:
            raise ValueError(
                "At least one crop type is required."
            )

        if self.get_crop_zones():
            raise ValueError(
                "Remove existing crop zones first."
            )

        # Validate all crops before creating any zones.
        for crop in crop_types:

            if crop not in SUPPORTED_CROPS:
                raise ValueError(
                    f"Unsupported crop type: {crop}"
                )

        zone_area = (
            self.total_area_m2 / len(crop_types)
        )

        for index, crop_type in enumerate(
            crop_types, start=1
        ):

            self.add_crop_zone(
                plot_id=f"P{index:03d}",
                crop_type=crop_type,
                plot_area_m2=zone_area
            )

        return self.get_crop_zones()

    def estimate_water_requirement(
        self,
        irrigation_depth_mm
    ):

        if not isfinite(irrigation_depth_mm):
            raise ValueError(
                "Irrigation depth must be finite."
            )

        if irrigation_depth_mm < 0:
            raise ValueError(
                "Irrigation depth cannot be negative."
            )

        return self.get_used_area() * irrigation_depth_mm

    def get_scenario_summary(self):

        used_area = self.get_used_area()

        utilisation_pct = (
            used_area / self.total_area_m2
        ) * 100

        water_summary = self.simulator.get_water_summary()

        return {
            "scenario_id": self.scenario_id,
            "scenario_name": self.scenario_name,
            "total_area_m2": self.total_area_m2,
            "cultivated_area_m2": used_area,
            "remaining_area_m2": self.get_remaining_area(),
            "land_utilisation_pct": utilisation_pct,
            "number_of_zones": len(self.get_crop_zones()),
            "available_water_l": water_summary[
                "available_water_l"
            ],
            "used_water_l": water_summary[
                "used_water_l"
            ],
            "remaining_water_l": water_summary[
                "remaining_water_l"
            ]
        }