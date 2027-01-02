"""Read-only Neural Network, Fuzzy Logic and GA telemetry projections for dashboard pages."""
import json
from pathlib import Path

from dashboard.result_tables import available_runs

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def model_information(root=PROJECT_ROOT):
    models = Path(root) / "models"
    artifacts_present = all((models / name).is_file() for name in
                            ("water_prediction.keras", "water_preprocessor.joblib"))
    metrics = {}
    error = None
    try:
        with (models / "model_metrics.json").open(encoding="utf-8-sig") as file:
            metrics = json.load(file)
        if not isinstance(metrics, dict):
            raise ValueError("Model metrics must be a JSON object.")
    except (OSError, ValueError) as exc:
        metrics, error = {}, str(exc)
    return {"artifacts_present": artifacts_present, "metrics": metrics, "metrics_error": error}


def hybrid_run(results):
    """Never show conventional placeholder values as AI outputs."""
    return available_runs(results).get("hybrid")


def prediction_rows(run):
    if not run:
        return []
    return [
        {
            "Day": day.day,
            "Plot ID": plot.plot_id,
            "Crop": plot.crop_type,
            "Area (m²)": plot.plot_area_m2,
            "Rainfall (mm)": plot.rainfall_mm,
            "Predicted irrigation (mm/day)": plot.predicted_water_l / plot.plot_area_m2,
            "NN predicted water (L)": plot.predicted_water_l,
            "Fuzzy recommended water (L)": plot.recommended_water_l,
            "GA allocated water (L)": plot.allocated_water_l,
            "Soil moisture before (%)": plot.soil_moisture_before_pct,
        }
        for day in run["history"] for plot in day.plot_results
    ]


def fuzzy_plot_rows(run, day_number=None):
    if not run:
        return []
    return [
        {
            "Day": day.day,
            "Plot ID": plot.plot_id,
            "Crop": plot.crop_type,
            "Area (m²)": plot.plot_area_m2,
            "Soil moisture before (%)": plot.soil_moisture_before_pct,
            "NN demand (mm/day)": (
                plot.predicted_water_l / plot.plot_area_m2
                if plot.plot_area_m2 > 0
                else 0.0
            ),
            "NN predicted water (L)": plot.predicted_water_l,
            "Priority score": plot.priority_score,
            "Priority level": plot.priority_level,
            "Water factor": (
                plot.recommended_water_l / plot.predicted_water_l
                if plot.predicted_water_l > 0
                else 0.0
            ),
            "Fuzzy recommended water (L)": plot.recommended_water_l,
        }
        for day in run["history"] if day_number is None or day.day == day_number
        for plot in day.plot_results
    ]


def ga_daily_rows(run):
    if not run:
        return []
    rows = []
    for day in run["history"]:
        ga = day.ga_optimization
        if ga is None:
            continue
        rows.append({
            "Day": day.day,
            "Best fitness": ga.best_fitness,
            "Satisfaction score": ga.satisfaction_score,
            "Utilisation score": ga.utilization_score,
            "Available water (L)": ga.available_water_l,
            "Recommended water (L)": ga.total_recommended_l,
            "GA proposed allocation (L)": ga.total_allocated_l,
            "Applied allocation (L)": day.allocated_water_l,
            "Generations": ga.generations_run,
            "Convergence generation": ga.convergence_generation,
            "Execution time (s)": ga.execution_time_s,
            "Constraints satisfied": ga.constraints_satisfied,
        })
    return rows


def ga_convergence_rows(run, day_number=None):
    if not run:
        return []
    rows = []
    for day in run["history"]:
        ga = day.ga_optimization
        if ga is None or (day_number is not None and day.day != day_number):
            continue
        for i, (best, mean) in enumerate(zip(ga.best_fitness_history, ga.mean_fitness_history)):
            rows.append({
                "Day": day.day,
                "History index": i,
                "Best fitness": best,
                "Mean fitness": mean,
                "Single-record history": len(ga.best_fitness_history) == 1,
            })
    return rows


def ga_plot_rows(run, day_number=None):
    if not run:
        return []
    return [
        {
            "Day": day.day,
            "Plot ID": plot.plot_id,
            "Crop": plot.crop_type,
            "Priority score": plot.priority_score,
            "Priority level": plot.priority_level,
            "Recommended water (L)": plot.recommended_water_l,
            "Allocated water (L)": plot.allocated_water_l,
            "Water shortage (L)": plot.water_shortage_l,
        }
        for day in run["history"] if day_number is None or day.day == day_number
        for plot in day.plot_results
    ]
