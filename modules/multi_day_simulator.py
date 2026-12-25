"""
Multi-day Simulation Engine.

Coordinates farming scenarios, irrigation strategies,
water allocation and daily soil water balance.

Supports conventional proportional irrigation and
hybrid Neural Network, Fuzzy Logic and Genetic Algorithm
irrigation strategies.
"""

from dataclasses import dataclass, replace
from math import isfinite, fsum
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from modules.genetic_algorithm import OptimizationResult

from config.settings import (
    DEFAULT_SIMULATION_DAYS,
    MAX_SIMULATION_DAYS,
    DEFAULT_WATER_SUPPLY_MODE,
    SUPPORTED_WATER_SUPPLY_MODES,
    DEFAULT_SAMPLE_IRRIGATION_DEPTH_MM,
    DEFAULT_EVAPOTRANSPIRATION_MM
)

from modules.water_balance import SoilWaterBalance


@dataclass(frozen=True)
class DailyPlotResult:

    day: int
    plot_id: str
    crop_type: str
    plot_area_m2: float

    rainfall_mm: float

    required_water_l: float
    allocated_water_l: float
    water_shortage_l: float

    soil_moisture_before_pct: float
    soil_moisture_after_pct: float

    effective_irrigation_mm: float
    effective_rainfall_mm: float

    evapotranspiration_mm: float
    drainage_mm: float
    predicted_water_l: float = 0.0
    recommended_water_l: float = 0.0
    priority_score: float = 0.0
    priority_level: str = "N/A"
    irrigation_strategy: str = "conventional"
    unmet_evapotranspiration_mm: float = 0.0
    irrigation_loss_mm: float = 0.0
    rainfall_loss_mm: float = 0.0


@dataclass(frozen=True)
class DailySimulationResult:

    day: int

    available_water_l: float
    required_water_l: float
    allocated_water_l: float
    water_shortage_l: float
    remaining_water_l: float

    average_soil_moisture_pct: float

    plot_results: tuple
    irrigation_strategy: str = "conventional"
    total_predicted_water_l: float = 0.0
    total_recommended_water_l: float = 0.0
    ga_optimization: "OptimizationResult | None" = None


class MultiDaySimulator:

    def __init__(
        self,
        scenario_manager,
        simulation_days=DEFAULT_SIMULATION_DAYS,
        water_supply_mode=DEFAULT_WATER_SUPPLY_MODE,
        irrigation_depth_mm=DEFAULT_SAMPLE_IRRIGATION_DEPTH_MM,
        irrigation_strategy="conventional",
        hybrid_pipeline=None
    ):

        if (
            type(simulation_days) is not int
            or not 1 <= simulation_days <= MAX_SIMULATION_DAYS
        ):
            raise ValueError(
                "Simulation duration must be an integer "
                "between 1 and 365 days."
            )

        if water_supply_mode not in SUPPORTED_WATER_SUPPLY_MODES:
            raise ValueError(
                "Unsupported water supply mode."
            )

        if (
            not isfinite(irrigation_depth_mm)
            or irrigation_depth_mm < 0
        ):
            raise ValueError(
                "Invalid irrigation depth."
            )

        if not scenario_manager.get_crop_zones():
            raise ValueError(
                "At least one crop zone is required."
            )

        self.manager = scenario_manager
        self.simulator = scenario_manager.simulator

        self.simulation_days = simulation_days
        self.water_supply_mode = water_supply_mode
        self.irrigation_depth_mm = irrigation_depth_mm
        if irrigation_strategy not in (
            "conventional",
            "hybrid"
        ):
            raise ValueError(
                "Unsupported irrigation strategy."
            )

        self.irrigation_strategy = irrigation_strategy
        self.hybrid_pipeline = hybrid_pipeline

        if (
            self.irrigation_strategy == "hybrid"
            and self.hybrid_pipeline is None
        ):
            from modules.hybrid_pipeline import (
                HybridIrrigationPipeline
            )

            self.hybrid_pipeline = (
                HybridIrrigationPipeline()
            )

        self.water_balance = SoilWaterBalance()

        self.current_day = 0
        self.history = []

    def simulate_day(
        self,
        rainfall_mm=None,
        evapotranspiration_mm=DEFAULT_EVAPOTRANSPIRATION_MM
    ):

        if self.current_day >= self.simulation_days:
            raise ValueError(
                "Simulation duration already completed."
            )

        if rainfall_mm is not None:

            if (
                not isfinite(rainfall_mm)
                or rainfall_mm < 0
            ):
                raise ValueError(
                    "Invalid daily rainfall."
                )

        if (
            not isfinite(evapotranspiration_mm)
            or evapotranspiration_mm < 0
        ):
            raise ValueError(
                "Invalid evapotranspiration."
            )

        plots = self.manager.get_crop_zones()

        if not plots:
            raise ValueError(
                "No crop zones available."
            )

        for plot in plots:
            self.simulator.validate_plot(plot)

        total_area = fsum(
            plot.plot_area_m2 for plot in plots
        )

        if total_area > self.manager.total_area_m2 + 1e-9:
            raise ValueError(
                "Cultivated area exceeds land capacity."
            )

        day = self.current_day + 1

        # Determine available water without modifying state.
        if self.water_supply_mode == "daily":

            available_water = (
                self.simulator.available_water_l
            )

        else:

            available_water = (
                self.simulator.remaining_water_l
            )

        # Prepare daily environmental inputs without
        # modifying the original crop plots.
        daily_plots = [
            replace(
                plot,
                rainfall_mm=(
                    plot.rainfall_mm
                    if rainfall_mm is None
                    else rainfall_mm
                )
            )
            for plot in plots
        ]

        predictions = {}
        decisions = {}
        ga_optimization = None

        if self.irrigation_strategy == "hybrid":

            # Execute Neural Network, Fuzzy Logic
            # and Genetic Algorithm.
            hybrid_result = self.hybrid_pipeline.run(
                daily_plots,
                available_water
            )
            ga_optimization = hybrid_result.ga_optimization

            predictions = {
                item.plot_id: item.predicted_water_l
                for item in hybrid_result.predictions
            }

            decisions = {
                item.plot_id: item
                for item in hybrid_result.decisions
            }

            requirements = {
                item.plot_id: item.recommended_water_l
                for item in hybrid_result.decisions
            }

            planned_allocations = {
                item.plot_id: item.allocated_water_l
                for item in hybrid_result.allocations
            }

        else:

            # Original conventional fixed-depth demand.
            requirements = {
                plot.plot_id: (
                    plot.plot_area_m2
                    * self.irrigation_depth_mm
                )
                for plot in daily_plots
            }

            conventional_demand = fsum(
                requirements.values()
            )

            allocation_ratio = (
                min(
                    1.0,
                    available_water / conventional_demand
                )
                if conventional_demand > 0
                else 0.0
            )

            planned_allocations = {
                plot_id: required * allocation_ratio
                for plot_id, required
                in requirements.items()
            }

        total_required = fsum(
            requirements.values()
        )

        pending_results = []

        remaining_budget = available_water

        # Calculate all results before updating state.
        for plot in daily_plots:

            required_water = requirements[
                plot.plot_id
            ]

            allocated_water = min(
                planned_allocations[plot.plot_id],
                max(0.0, remaining_budget)
            )

            remaining_budget -= allocated_water

            daily_rainfall = plot.rainfall_mm

            decision = decisions.get(plot.plot_id)

            balance = self.water_balance.calculate(
                soil_moisture_pct=plot.soil_moisture_pct,
                rainfall_mm=daily_rainfall,
                irrigation_l=allocated_water,
                plot_area_m2=plot.plot_area_m2,
                evapotranspiration_mm=evapotranspiration_mm
            )

            result = DailyPlotResult(
                day=day,
                plot_id=plot.plot_id,
                crop_type=plot.crop_type,
                plot_area_m2=plot.plot_area_m2,

                rainfall_mm=daily_rainfall,

                required_water_l=required_water,
                allocated_water_l=allocated_water,

                water_shortage_l=max(
                    0.0,
                    required_water - allocated_water
                ),

                soil_moisture_before_pct=(
                    balance.soil_moisture_before_pct
                ),

                soil_moisture_after_pct=(
                    balance.soil_moisture_after_pct
                ),

                effective_irrigation_mm=(
                    balance.effective_irrigation_mm
                ),

                effective_rainfall_mm=(
                    balance.effective_rainfall_mm
                ),

                evapotranspiration_mm=(
                    balance.evapotranspiration_mm
                ),

                drainage_mm=balance.drainage_mm,

                predicted_water_l=predictions.get(
                    plot.plot_id,
                    0.0
                ),

                recommended_water_l=required_water,

                priority_score=(
                    decision.priority_score
                    if decision is not None
                    else 0.0
                ),

                priority_level=(
                    decision.priority_level
                    if decision is not None
                    else "N/A"
                ),

                unmet_evapotranspiration_mm=(
                    balance.unmet_evapotranspiration_mm
                ),

                irrigation_loss_mm=(
                    balance.irrigation_loss_mm
                ),

                rainfall_loss_mm=(
                    balance.rainfall_loss_mm
                ),

                irrigation_strategy=self.irrigation_strategy
            )

            pending_results.append(result)

        total_allocated = (
            available_water - remaining_budget
        )

        # Commit changes only after calculations succeed.
        if self.water_supply_mode == "daily":
            self.simulator.reset_water_supply()

        self.simulator.consume_water(
            total_allocated
        )

        for result in pending_results:

            plot = self.simulator.get_plot(
                result.plot_id
            )

            plot.soil_moisture_pct = (
                result.soil_moisture_after_pct
            )

        # Area-weighted soil moisture.
        average_moisture = (
            fsum(
                result.soil_moisture_after_pct
                * result.plot_area_m2
                for result in pending_results
            )
            / total_area
        )

        daily_result = DailySimulationResult(
            day=day,

            available_water_l=available_water,

            required_water_l=total_required,

            allocated_water_l=total_allocated,

            ga_optimization=ga_optimization,

            water_shortage_l=max(
                0.0,
                total_required - total_allocated
            ),

            remaining_water_l=(
                self.simulator.remaining_water_l
            ),

            average_soil_moisture_pct=average_moisture,

            plot_results=tuple(pending_results),

            irrigation_strategy=(
                self.irrigation_strategy
            ),

            total_predicted_water_l=fsum(
                predictions.values()
            ),

            total_recommended_water_l=total_required
        )

        self.history.append(daily_result)

        self.current_day = day

        return daily_result

    def run(self, rainfall_schedule=None):

        remaining_days = (
            self.simulation_days - self.current_day
        )

        if rainfall_schedule is not None:

            if len(rainfall_schedule) != remaining_days:
                raise ValueError(
                    "Rainfall schedule must match "
                    "remaining simulation days."
                )

            for rainfall in rainfall_schedule:

                if (
                    not isfinite(rainfall)
                    or rainfall < 0
                ):
                    raise ValueError(
                        "Invalid rainfall schedule."
                    )

        for index in range(remaining_days):

            rainfall = (
                None
                if rainfall_schedule is None
                else rainfall_schedule[index]
            )

            self.simulate_day(
                rainfall_mm=rainfall
            )

        return self.get_history()

    def get_history(self):

        return list(self.history)

    def get_summary(self):

        total_required = fsum(
            result.required_water_l
            for result in self.history
        )

        total_allocated = fsum(
            result.allocated_water_l
            for result in self.history
        )

        total_shortage = fsum(
            result.water_shortage_l
            for result in self.history
        )

        coverage = (
            total_allocated / total_required * 100
            if total_required > 0
            else 100.0
        )

        if self.history:

            final_moisture = (
                self.history[-1]
                .average_soil_moisture_pct
            )

            total_water_supplied = (
                fsum(
                    result.available_water_l
                    for result in self.history
                )
                if self.water_supply_mode == "daily"
                else self.history[0].available_water_l
            )

        else:

            final_moisture = None
            total_water_supplied = 0.0

        return {
            "scenario_name": self.manager.scenario_name,
            "irrigation_strategy": (
                self.irrigation_strategy
            ),

            "total_predicted_water_l": fsum(
                result.total_predicted_water_l
                for result in self.history
            ),

            "total_recommended_water_l": fsum(
                result.total_recommended_water_l
                for result in self.history
            ),

            "simulation_days": self.simulation_days,

            "completed_days": self.current_day,

            "water_supply_mode": self.water_supply_mode,

            "total_water_supplied_l": total_water_supplied,

            "total_required_water_l": total_required,

            "total_allocated_water_l": total_allocated,

            "total_water_shortage_l": total_shortage,

            "remaining_water_l": (
                self.simulator.remaining_water_l
            ),

            "demand_coverage_pct": coverage,

            "final_average_soil_moisture_pct": (
                final_moisture
            )
        }