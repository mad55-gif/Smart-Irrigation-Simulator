"""
Environmental Simulation Engine.

Responsible for:
- Managing crop plots
- Validating environmental inputs
- Water unit conversion
- Water resource management
"""

from math import isfinite

from config.settings import SUPPORTED_CROPS
from modules.contracts import CropPlot


class EnvironmentalSimulator:

    def __init__(self, available_water_l):

        if not isfinite(available_water_l):
            raise ValueError("Water supply must be finite.")

        if available_water_l < 0:
            raise ValueError("Water supply cannot be negative.")

        self.available_water_l = float(available_water_l)
        self.remaining_water_l = float(available_water_l)
        self.plots = {}

    def validate_plot(self, plot):

        if not plot.plot_id.strip():
            raise ValueError("Plot ID is required.")

        if plot.crop_type not in SUPPORTED_CROPS:
            raise ValueError("Unsupported crop type.")

        numeric_values = [
            plot.plot_area_m2,
            plot.soil_moisture_pct,
            plot.rainfall_mm,
            plot.temperature_c,
            plot.humidity_pct
        ]

        if not all(isfinite(v) for v in numeric_values):
            raise ValueError("Inputs must be finite numbers.")

        if plot.plot_area_m2 <= 0:
            raise ValueError("Plot area must be positive.")

        if not 0 <= plot.soil_moisture_pct <= 100:
            raise ValueError(
                "Soil moisture must be between 0 and 100."
            )

        if not 0 <= plot.humidity_pct <= 100:
            raise ValueError(
                "Humidity must be between 0 and 100."
            )

        if plot.rainfall_mm < 0:
            raise ValueError("Rainfall cannot be negative.")

        return True

    def add_plot(self, plot):

        self.validate_plot(plot)

        if plot.plot_id in self.plots:
            raise ValueError("Plot ID already exists.")

        self.plots[plot.plot_id] = plot

    def remove_plot(self, plot_id):

        if plot_id not in self.plots:
            raise ValueError("Plot not found.")

        del self.plots[plot_id]

    def get_plot(self, plot_id):

        if plot_id not in self.plots:
            raise ValueError("Plot not found.")

        return self.plots[plot_id]

    def get_all_plots(self):
        return list(self.plots.values())

    def get_total_plot_area(self):

        return sum(
            plot.plot_area_m2
            for plot in self.plots.values()
        )

    @staticmethod
    def mm_to_litres(depth_mm, area_m2):

        if not all(isfinite(v) for v in [depth_mm, area_m2]):
            raise ValueError("Values must be finite.")

        if depth_mm < 0 or area_m2 <= 0:
            raise ValueError("Invalid depth or area.")

        return depth_mm * area_m2

    @staticmethod
    def litres_to_mm(volume_l, area_m2):

        if not all(isfinite(v) for v in [volume_l, area_m2]):
            raise ValueError("Values must be finite.")

        if volume_l < 0 or area_m2 <= 0:
            raise ValueError("Invalid volume or area.")

        return volume_l / area_m2

    def consume_water(self, amount_l):

        if not isfinite(amount_l) or amount_l < 0:
            raise ValueError("Invalid water amount.")

        if amount_l > self.remaining_water_l:
            raise ValueError("Insufficient water supply.")

        self.remaining_water_l -= amount_l

        return self.remaining_water_l

    def get_water_summary(self):

        return {
            "available_water_l": self.available_water_l,
            "used_water_l": (
                self.available_water_l
                - self.remaining_water_l
            ),
            "remaining_water_l": self.remaining_water_l
        }

    def reset_water_supply(self):

        self.remaining_water_l = self.available_water_l