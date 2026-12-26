"""Reproducible, paired evaluation of conventional and hybrid irrigation.

This module consumes the public simulation contracts; it does not change
the AI models or the soil water balance. CSV volumes are in litres unless
explicitly labelled otherwise.
"""
from __future__ import annotations

import csv
from dataclasses import asdict, dataclass
from math import fsum, isfinite
from pathlib import Path
from statistics import mean, pstdev
from typing import Callable, Sequence

from config.scenario_config import get_available_scenarios, get_scenario_config
from config.settings import (
    DEFAULT_EVAPOTRANSPIRATION_MM,
    DEFAULT_SAMPLE_IRRIGATION_DEPTH_MM,
    DEFAULT_SOIL_MOISTURE_PCT,
    DEFAULT_TEMPERATURE_C,
    DEFAULT_HUMIDITY_PCT,
    MAX_SIMULATION_DAYS,
    SUPPORTED_CROPS,
    SUPPORTED_WATER_SUPPLY_MODES,
)
from modules.multi_day_simulator import MultiDaySimulator
from modules.scenario_manager import ScenarioManager

DEFAULT_RAINFALL_SCHEDULE = (0.0, 0.0, 5.0, 0.0, 10.0, 0.0, 0.0)
STRATEGIES = ("conventional", "hybrid")

# Multiply depths by their own plot areas before aggregation.
DEPTH_FIELDS = (
    "effective_irrigation_mm", "effective_rainfall_mm",
    "evapotranspiration_mm", "unmet_evapotranspiration_mm",
    "irrigation_loss_mm", "rainfall_loss_mm", "drainage_mm",
)
VOLUME_FIELDS = tuple(field.removesuffix("_mm") + "_l" for field in DEPTH_FIELDS)


def _number(value, name, minimum=0, maximum=None):
    if (isinstance(value, bool) or not isinstance(value, (int, float))
            or not isfinite(value) or value < minimum
            or (maximum is not None and value > maximum)):
        raise ValueError(f"Invalid {name}: {value!r}")


@dataclass(frozen=True)
class ExperimentConfig:
    experiment_id: str
    scenario_id: str
    water_supply_mode: str
    irrigation_strategy: str
    rainfall_schedule: tuple[float, ...] = DEFAULT_RAINFALL_SCHEDULE
    crop_types: tuple[str, ...] = tuple(SUPPORTED_CROPS)
    total_area_m2: float | None = None
    available_water_l: float | None = None
    initial_soil_moisture_pct: float = DEFAULT_SOIL_MOISTURE_PCT
    temperature_c: float = DEFAULT_TEMPERATURE_C
    humidity_pct: float = DEFAULT_HUMIDITY_PCT
    evapotranspiration_mm: float = DEFAULT_EVAPOTRANSPIRATION_MM
    irrigation_depth_mm: float = DEFAULT_SAMPLE_IRRIGATION_DEPTH_MM

    def __post_init__(self):
        if not isinstance(self.experiment_id, str) or not self.experiment_id.strip():
            raise ValueError("Experiment ID must be non-empty.")
        get_scenario_config(self.scenario_id)
        if self.water_supply_mode not in SUPPORTED_WATER_SUPPLY_MODES:
            raise ValueError("Unsupported water supply mode.")
        if self.irrigation_strategy not in STRATEGIES:
            raise ValueError("Unsupported irrigation strategy.")
        object.__setattr__(self, "rainfall_schedule", tuple(self.rainfall_schedule))
        object.__setattr__(self, "crop_types", tuple(self.crop_types))
        if not 1 <= len(self.rainfall_schedule) <= MAX_SIMULATION_DAYS:
            raise ValueError("Rainfall schedule must contain 1 to 365 days.")
        for rain in self.rainfall_schedule:
            _number(rain, "rainfall")
        if not self.crop_types or any(c not in SUPPORTED_CROPS for c in self.crop_types):
            raise ValueError("Select at least one supported crop.")
        if self.total_area_m2 is not None:
            _number(self.total_area_m2, "area")
            if self.total_area_m2 == 0:
                raise ValueError("Area must be positive.")
        if self.available_water_l is not None:
            _number(self.available_water_l, "water supply")
        _number(self.initial_soil_moisture_pct, "soil moisture", maximum=100)
        _number(self.humidity_pct, "humidity", maximum=100)
        _number(self.temperature_c, "temperature", minimum=-273.15)
        _number(self.evapotranspiration_mm, "evapotranspiration")
        _number(self.irrigation_depth_mm, "irrigation depth")

    @property
    def simulation_days(self):
        return len(self.rainfall_schedule)


@dataclass(frozen=True)
class ExperimentResult:
    config: ExperimentConfig
    summary: dict
    daily_rows: tuple[dict, ...]
    plot_rows: tuple[dict, ...]
    ga_rows: tuple[dict, ...]


def default_experiments() -> list[ExperimentConfig]:
    """3 farm sizes x 2 supply modes x 2 strategies, with stable IDs."""
    return [
        ExperimentConfig(f"EXP{i:02d}", scenario, mode, strategy)
        for i, (scenario, mode, strategy) in enumerate(
            ((s, m, a) for s in get_available_scenarios()
             for m in SUPPORTED_WATER_SUPPLY_MODES for a in STRATEGIES),
            start=1,
        )
    ]


def _pct(numerator, denominator):
    """Undefined ratios are blank in CSV, not zero or infinity."""
    return 100.0 * numerator / denominator if denominator > 0 else None


def _coverage(allocated, demand):
    # Preserve simulator convention: zero demand is fully covered.
    return _pct(allocated, demand) if demand > 0 else 100.0


def _plot_volumes(plots):
    return {
        volume: fsum(getattr(p, depth) * p.plot_area_m2 for p in plots)
        for depth, volume in zip(DEPTH_FIELDS, VOLUME_FIELDS)
    }


def run_experiment(config: ExperimentConfig, hybrid_pipeline=None) -> ExperimentResult:
    """Use a new scenario per run so neither strategy inherits soil or reservoir state."""
    manager = ScenarioManager(config.scenario_id, config.total_area_m2,
                              config.available_water_l)
    area = manager.total_area_m2
    for i, crop in enumerate(config.crop_types, start=1):
        manager.add_crop_zone(
            plot_id=f"P{i:03d}", crop_type=crop,
            plot_area_m2=area / len(config.crop_types),
            soil_moisture_pct=config.initial_soil_moisture_pct,
            temperature_c=config.temperature_c, humidity_pct=config.humidity_pct,
            rainfall_mm=0.0,
        )
    sim = MultiDaySimulator(
        manager, simulation_days=config.simulation_days,
        water_supply_mode=config.water_supply_mode,
        irrigation_depth_mm=config.irrigation_depth_mm,
        irrigation_strategy=config.irrigation_strategy,
        hybrid_pipeline=hybrid_pipeline if config.irrigation_strategy == "hybrid" else None,
    )

    common = {
        "experiment_id": config.experiment_id,
        "scenario_id": config.scenario_id,
        "water_supply_mode": config.water_supply_mode,
        "irrigation_strategy": config.irrigation_strategy,
    }
    hybrid = config.irrigation_strategy == "hybrid"
    daily_rows, plot_rows, ga_rows = [], [], []
    for rain in config.rainfall_schedule:
        day = sim.simulate_day(rainfall_mm=rain,
                               evapotranspiration_mm=config.evapotranspiration_mm)
        ga = day.ga_optimization
        if hybrid and ga is None:
            raise RuntimeError("Hybrid run did not return GA telemetry; update to 5903aba.")
        if ga is not None and not ga.constraints_satisfied:
            raise RuntimeError(f"GA constraints failed in {config.experiment_id}, day {day.day}.")
        volumes = _plot_volumes(day.plot_results)
        daily_rows.append({
            **common, "day": day.day, "rainfall_mm": rain,
            "available_water_l": day.available_water_l,
            "required_water_l": day.required_water_l,
            "nn_predicted_water_l": day.total_predicted_water_l if hybrid else None,
            "fuzzy_recommended_water_l": day.total_recommended_water_l if hybrid else None,
            "allocated_water_l": day.allocated_water_l,
            "water_shortage_l": day.water_shortage_l,
            "remaining_water_l": day.remaining_water_l,
            "demand_coverage_pct": _coverage(day.allocated_water_l, day.required_water_l),
            "average_soil_moisture_pct": day.average_soil_moisture_pct,
            **volumes,
            "ga_best_fitness": ga.best_fitness if ga else None,
            "ga_satisfaction_score": ga.satisfaction_score if ga else None,
            "ga_utilization_score": ga.utilization_score if ga else None,
            "ga_generations_run": ga.generations_run if ga else None,
            "ga_convergence_generation": ga.convergence_generation if ga else None,
            "ga_execution_time_s": ga.execution_time_s if ga else None,
            "ga_constraints_satisfied": ga.constraints_satisfied if ga else None,
        })
        for plot in day.plot_results:
            row = asdict(plot)
            if not hybrid:
                for name in ("predicted_water_l", "recommended_water_l",
                             "priority_score", "priority_level"):
                    row[name] = None
            plot_rows.append({**common, **row})
        if ga:
            best, avg = ga.best_fitness_history, ga.mean_fitness_history
            if len(best) != len(avg) or not best:
                raise RuntimeError("Incomplete GA fitness histories.")
            for index, (best_score, mean_score) in enumerate(zip(best, avg)):
                ga_rows.append({
                    **common, "day": day.day, "history_index": index,
                    "best_fitness": best_score, "mean_fitness": mean_score,
                    "generations_run": ga.generations_run,
                    "convergence_generation": ga.convergence_generation,
                    "single_record_history": len(best) == 1,
                })

    source = sim.get_summary()
    supplied = source["total_water_supplied_l"]
    allocated = source["total_allocated_water_l"]
    moisture = [r["average_soil_moisture_pct"] for r in daily_rows]
    ga_days = [r for r in daily_rows if r["ga_best_fitness"] is not None]
    summary = {
        **common, "scenario_name": source["scenario_name"],
        "total_area_m2": area, "crop_types": "|".join(config.crop_types),
        "number_of_zones": len(config.crop_types),
        "simulation_days": config.simulation_days,
        "water_budget_l": manager.available_water_l,
        "rainfall_schedule_mm": "|".join(map(str, config.rainfall_schedule)),
        "initial_soil_moisture_pct": config.initial_soil_moisture_pct,
        "temperature_c": config.temperature_c, "humidity_pct": config.humidity_pct,
        "daily_et_target_mm": config.evapotranspiration_mm,
        "conventional_depth_mm": config.irrigation_depth_mm,
        "total_rainfall_mm": fsum(config.rainfall_schedule),
        "total_water_supplied_l": supplied,
        "total_predicted_water_l": source["total_predicted_water_l"] if hybrid else None,
        "total_fuzzy_recommended_water_l": source["total_recommended_water_l"] if hybrid else None,
        "total_required_water_l": source["total_required_water_l"],
        "total_allocated_water_l": allocated,
        "total_water_shortage_l": source["total_water_shortage_l"],
        "cumulative_unused_water_l": max(0.0, supplied - allocated),
        "last_day_remaining_water_l": source["remaining_water_l"],
        "water_supply_utilization_pct": _pct(allocated, supplied),
        "demand_coverage_pct": source["demand_coverage_pct"],
        "zero_demand_days": sum(r["required_water_l"] == 0 for r in daily_rows),
        "final_average_soil_moisture_pct": moisture[-1],
        "mean_daily_soil_moisture_pct": mean(moisture),
        "min_daily_soil_moisture_pct": min(moisture),
        "max_daily_soil_moisture_pct": max(moisture),
        "daily_moisture_std_pp": pstdev(moisture),
        "min_plot_day_soil_moisture_pct": min(r["soil_moisture_after_pct"] for r in plot_rows),
        **{"total_" + field: fsum(r[field] for r in daily_rows) for field in VOLUME_FIELDS},
        "ga_days": len(ga_days),
        "mean_ga_best_fitness": mean(r["ga_best_fitness"] for r in ga_days) if ga_days else None,
        "mean_ga_satisfaction_score": mean(r["ga_satisfaction_score"] for r in ga_days) if ga_days else None,
        "mean_ga_utilization_score": mean(r["ga_utilization_score"] for r in ga_days) if ga_days else None,
        "mean_ga_generations_run": mean(r["ga_generations_run"] for r in ga_days) if ga_days else None,
        "mean_ga_convergence_generation": mean(r["ga_convergence_generation"] for r in ga_days) if ga_days else None,
        "total_ga_execution_time_s": fsum(r["ga_execution_time_s"] for r in ga_days) if ga_days else None,
        "all_ga_constraints_satisfied": all(r["ga_constraints_satisfied"] for r in ga_days) if ga_days else None,
    }
    return ExperimentResult(config, summary, tuple(daily_rows),
                            tuple(plot_rows), tuple(ga_rows))


# Compare only experiments with identical environmental and budget inputs.
PAIR_FIELDS = (
    "scenario_id", "water_supply_mode", "total_area_m2", "crop_types",
    "simulation_days", "water_budget_l", "rainfall_schedule_mm",
    "initial_soil_moisture_pct", "temperature_c", "humidity_pct",
    "daily_et_target_mm", "conventional_depth_mm",
)


def compare_pair(conventional: ExperimentResult, hybrid: ExperimentResult) -> dict:
    c, h = conventional.summary, hybrid.summary
    if (c["irrigation_strategy"], h["irrigation_strategy"]) != STRATEGIES:
        raise ValueError("Expected conventional and hybrid results in that order.")
    if any(c[field] != h[field] for field in PAIR_FIELDS):
        raise ValueError("Cannot compare mismatched experiment conditions.")
    saved = c["total_allocated_water_l"] - h["total_allocated_water_l"]
    return {
        **{key: c[key] for key in PAIR_FIELDS},
        "conventional_experiment_id": c["experiment_id"],
        "hybrid_experiment_id": h["experiment_id"],
        "total_water_supplied_l": c["total_water_supplied_l"],
        "conventional_water_used_l": c["total_allocated_water_l"],
        "hybrid_water_used_l": h["total_allocated_water_l"],
        "water_saved_l": saved,
        "water_saving_pct": _pct(saved, c["total_allocated_water_l"]),
        "conventional_demand_l": c["total_required_water_l"],
        "hybrid_demand_l": h["total_required_water_l"],
        "conventional_shortage_l": c["total_water_shortage_l"],
        "hybrid_shortage_l": h["total_water_shortage_l"],
        "conventional_demand_coverage_pct": c["demand_coverage_pct"],
        "hybrid_demand_coverage_pct": h["demand_coverage_pct"],
        "conventional_final_moisture_pct": c["final_average_soil_moisture_pct"],
        "hybrid_final_moisture_pct": h["final_average_soil_moisture_pct"],
        "final_moisture_difference_pp": h["final_average_soil_moisture_pct"] - c["final_average_soil_moisture_pct"],
        "conventional_unmet_et_l": c["total_unmet_evapotranspiration_l"],
        "hybrid_unmet_et_l": h["total_unmet_evapotranspiration_l"],
        "unmet_et_difference_l": h["total_unmet_evapotranspiration_l"] - c["total_unmet_evapotranspiration_l"],
        "conventional_drainage_l": c["total_drainage_l"],
        "hybrid_drainage_l": h["total_drainage_l"],
        "conventional_irrigation_loss_l": c["total_irrigation_loss_l"],
        "hybrid_irrigation_loss_l": h["total_irrigation_loss_l"],
    }


def run_experiments(configs: Sequence[ExperimentConfig] | None = None,
                    hybrid_pipeline=None,
                    progress: Callable[[ExperimentConfig], None] | None = None):
    """Reuse trained artifacts, but create fresh environments for every experiment."""
    configs = list(default_experiments() if configs is None else configs)
    if not configs or len({cfg.experiment_id for cfg in configs}) != len(configs):
        raise ValueError("Provide non-empty experiments with unique IDs.")
    if hybrid_pipeline is None and any(cfg.irrigation_strategy == "hybrid" for cfg in configs):
        from modules.hybrid_pipeline import HybridIrrigationPipeline
        hybrid_pipeline = HybridIrrigationPipeline()
    results = []
    for cfg in configs:
        if progress:
            progress(cfg)
        results.append(run_experiment(cfg, hybrid_pipeline))
    return results


def paired_comparisons(results: Sequence[ExperimentResult]) -> list[dict]:
    pairs = {}
    for result in results:
        key = tuple(result.summary[field] for field in PAIR_FIELDS)
        group = pairs.setdefault(key, {})
        strategy = result.config.irrigation_strategy
        if strategy in group:
            raise ValueError("Duplicate strategy under the same experiment conditions.")
        group[strategy] = result
    if any(set(group) != set(STRATEGIES) for group in pairs.values()):
        raise ValueError("Each condition must have both strategies for paired export.")
    return [compare_pair(group["conventional"], group["hybrid"])
            for group in pairs.values()]


OUTPUT_FILES = (
    "experiment_summary.csv", "comparison_summary.csv", "daily_results.csv",
    "plot_results.csv", "ga_convergence.csv",
)


def export_results(results: Sequence[ExperimentResult], output_dir: str | Path,
                   *, overwrite: bool = False) -> dict[str, int]:
    """Write five CSVs after validating complete pairs and protecting existing files."""
    if not results or len({r.config.experiment_id for r in results}) != len(results):
        raise ValueError("Export requires results with unique experiment IDs.")
    rows_by_file = dict(zip(OUTPUT_FILES, (
        [r.summary for r in results], paired_comparisons(results),
        [row for r in results for row in r.daily_rows],
        [row for r in results for row in r.plot_rows],
        [row for r in results for row in r.ga_rows],
    )))
    if not all(rows_by_file.values()):
        raise ValueError("Export requires non-empty simulation and GA results.")
    output_dir = Path(output_dir)
    paths = {name: output_dir / name for name in OUTPUT_FILES}
    if not overwrite and any(p.exists() for p in paths.values()):
        raise FileExistsError("Evaluation CSVs already exist. Use a new directory or --overwrite.")
    # Validate schemas before writing; no silently dropped or extra columns.
    for name, rows in rows_by_file.items():
        expected = set(rows[0])
        if any(set(row) != expected for row in rows):
            raise ValueError(f"Inconsistent row schema for {name}")
    output_dir.mkdir(parents=True, exist_ok=True)
    for name, rows in rows_by_file.items():
        with paths[name].open("w" if overwrite else "x", encoding="utf-8", newline="") as file:
            writer = csv.DictWriter(file, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
    return {name: len(rows) for name, rows in rows_by_file.items()}
