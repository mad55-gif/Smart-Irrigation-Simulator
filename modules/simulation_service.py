"""Streamlit-independent service for the project's existing irrigation backend."""
from dataclasses import asdict, dataclass
from math import fsum

from config.scenario_config import get_available_scenarios, get_scenario_config
from config.settings import (
    DEFAULT_HUMIDITY_PCT,
    DEFAULT_RAINFALL_MM,
    DEFAULT_SAMPLE_IRRIGATION_DEPTH_MM,
    DEFAULT_SIMULATION_DAYS,
    DEFAULT_SOIL_MOISTURE_PCT,
    DEFAULT_TEMPERATURE_C,
    DEFAULT_WATER_SUPPLY_MODE,
    MAX_SIMULATION_DAYS,
    SUPPORTED_CROPS,
)
from modules.evaluation import ExperimentConfig
from modules.multi_day_simulator import MultiDaySimulator
from modules.scenario_manager import ScenarioManager


@dataclass(frozen=True)
class SimulationConfig:
    scenario_id: str = "backyard"
    total_area_m2: float | None = None
    available_water_l: float | None = None
    crop_types: tuple[str, ...] = tuple(SUPPORTED_CROPS)
    soil_moisture_pct: float = DEFAULT_SOIL_MOISTURE_PCT
    rainfall_mm: float = DEFAULT_RAINFALL_MM
    temperature_c: float = DEFAULT_TEMPERATURE_C
    humidity_pct: float = DEFAULT_HUMIDITY_PCT
    simulation_days: int = DEFAULT_SIMULATION_DAYS
    water_supply_mode: str = DEFAULT_WATER_SUPPLY_MODE
    irrigation_depth_mm: float = DEFAULT_SAMPLE_IRRIGATION_DEPTH_MM
    strategy: str = "compare"

    def __post_init__(self):
        if type(self.simulation_days) is not int or not (
            1 <= self.simulation_days <= MAX_SIMULATION_DAYS
        ):
            raise ValueError("Simulation duration must be 1 to 365 whole days.")
        if self.strategy not in ("conventional", "hybrid", "compare"):
            raise ValueError("Unknown irrigation strategy.")
        if isinstance(self.crop_types, str):
            raise ValueError("Select crops from the supported crop list.")
        crops = tuple(self.crop_types)
        if len(set(crops)) != len(crops):
            raise ValueError("Select each crop type only once.")
        object.__setattr__(self, "crop_types", crops)
        # Reuse the existing backend evaluation input validation.
        ExperimentConfig(
            experiment_id="dashboard",
            scenario_id=self.scenario_id,
            water_supply_mode=self.water_supply_mode,
            irrigation_strategy="hybrid" if self.strategy == "hybrid" else "conventional",
            rainfall_schedule=(self.rainfall_mm,) * self.simulation_days,
            crop_types=crops,
            total_area_m2=self.total_area_m2,
            available_water_l=self.available_water_l,
            initial_soil_moisture_pct=self.soil_moisture_pct,
            temperature_c=self.temperature_c,
            humidity_pct=self.humidity_pct,
            irrigation_depth_mm=self.irrigation_depth_mm,
        )


def get_scenario_options():
    """Return copies of the official project presets, keyed by scenario ID."""
    return {key: get_scenario_config(key) for key in get_available_scenarios()}


def _run_strategy(config, strategy, hybrid_pipeline=None):
    # Fresh soil and water state for every strategy and every submission.
    manager = ScenarioManager(
        config.scenario_id, config.total_area_m2, config.available_water_l
    )
    area = manager.total_area_m2 / len(config.crop_types)
    for index, crop in enumerate(config.crop_types, start=1):
        manager.add_crop_zone(
            plot_id=f"P{index:03d}",
            crop_type=crop,
            plot_area_m2=area,
            soil_moisture_pct=config.soil_moisture_pct,
            rainfall_mm=config.rainfall_mm,
            temperature_c=config.temperature_c,
            humidity_pct=config.humidity_pct,
        )
    simulator = MultiDaySimulator(
        scenario_manager=manager,
        simulation_days=config.simulation_days,
        water_supply_mode=config.water_supply_mode,
        irrigation_depth_mm=config.irrigation_depth_mm,
        irrigation_strategy=strategy,
        hybrid_pipeline=hybrid_pipeline if strategy == "hybrid" else None,
    )
    history = simulator.run(
        rainfall_schedule=[config.rainfall_mm] * config.simulation_days
    )
    return {
        "history": history,
        "summary": simulator.get_summary(),
        "scenario_summary": manager.get_scenario_summary(),
    }


def _volume(run, field):
    return fsum(
        getattr(plot, field) * plot.plot_area_m2
        for day in run["history"]
        for plot in day.plot_results
    )


def _compare(conventional, hybrid):
    c, h = conventional["summary"], hybrid["summary"]
    c_used, h_used = c["total_allocated_water_l"], h["total_allocated_water_l"]
    saved = c_used - h_used
    return {
        "conventional_water_used_l": c_used,
        "hybrid_water_used_l": h_used,
        "water_saved_l": saved,
        "water_saving_pct": 100 * saved / c_used if c_used else None,
        "conventional_final_moisture_pct": c["final_average_soil_moisture_pct"],
        "hybrid_final_moisture_pct": h["final_average_soil_moisture_pct"],
        "final_moisture_difference_pp": (
            h["final_average_soil_moisture_pct"] - c["final_average_soil_moisture_pct"]
        ),
        "conventional_unmet_et_l": _volume(conventional, "unmet_evapotranspiration_mm"),
        "hybrid_unmet_et_l": _volume(hybrid, "unmet_evapotranspiration_mm"),
        "conventional_drainage_l": _volume(conventional, "drainage_mm"),
        "hybrid_drainage_l": _volume(hybrid, "drainage_mm"),
    }


def run_simulation(config: SimulationConfig, *, hybrid_pipeline=None):
    """Run the chosen strategies. Return legacy page keys plus paired results.

    A hybrid pipeline is constructed by the existing simulator only if needed.
    Optional injection supports deterministic service tests without model loading.
    """
    if not isinstance(config, SimulationConfig):
        raise TypeError("Expected SimulationConfig.")
    strategies = ("conventional", "hybrid") if config.strategy == "compare" else (config.strategy,)
    runs = {strategy: _run_strategy(config, strategy, hybrid_pipeline) for strategy in strategies}
    primary = "hybrid" if "hybrid" in runs else "conventional"
    comparison = _compare(runs["conventional"], runs["hybrid"]) if config.strategy == "compare" else None
    return {
        **runs[primary],
        "config": asdict(config),
        "strategies": runs,
        "primary_strategy": primary,
        "comparison": comparison,
    }
