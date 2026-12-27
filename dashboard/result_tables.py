"""Read-only projections of saved simulation results; no model execution."""
from math import fsum

LABELS = {"conventional": "Conventional", "hybrid": "Hybrid AI"}


def available_runs(results):
    if not results:
        return {}
    if results.get("strategies"):
        return results["strategies"]
    # Backward compatibility with the initial dashboard session contract.
    return {results["summary"].get("irrigation_strategy", "conventional"): results}


def _volume(plots, field):
    return fsum(getattr(plot, field) * plot.plot_area_m2 for plot in plots)


def daily_rows(runs):
    rows = []
    for strategy, run in runs.items():
        for day in run["history"]:
            rows.append({
                "Strategy": LABELS[strategy],
                "Day": day.day,
                "Available water (L)": day.available_water_l,
                "Required water (L)": day.required_water_l,
                "Allocated water (L)": day.allocated_water_l,
                "Water shortage (L)": day.water_shortage_l,
                "Remaining water (L)": day.remaining_water_l,
                "Average soil moisture (%)": day.average_soil_moisture_pct,
                "NN predicted water (L)": day.total_predicted_water_l if strategy == "hybrid" else None,
                "Fuzzy recommended water (L)": day.total_recommended_water_l if strategy == "hybrid" else None,
                "Unmet ET (L)": _volume(day.plot_results, "unmet_evapotranspiration_mm"),
                "Drainage (L)": _volume(day.plot_results, "drainage_mm"),
                "Effective irrigation (L)": _volume(day.plot_results, "effective_irrigation_mm"),
                "Effective rainfall (L)": _volume(day.plot_results, "effective_rainfall_mm"),
                "Evapotranspiration (L)": _volume(day.plot_results, "evapotranspiration_mm"),
                "Irrigation loss (L)": _volume(day.plot_results, "irrigation_loss_mm"),
                "Rainfall loss (L)": _volume(day.plot_results, "rainfall_loss_mm"),
            })
    return rows


def plot_rows(runs):
    rows = []
    for strategy, run in runs.items():
        for day in run["history"]:
            for plot in day.plot_results:
                rows.append({
                    "Strategy": LABELS[strategy],
                    "Day": plot.day,
                    "Plot ID": plot.plot_id,
                    "Crop": plot.crop_type,
                    "Area (m²)": plot.plot_area_m2,
                    "Rainfall (mm)": plot.rainfall_mm,
                    "NN predicted water (L)": plot.predicted_water_l if strategy == "hybrid" else None,
                    "Fuzzy recommended water (L)": plot.recommended_water_l if strategy == "hybrid" else None,
                    "Priority score": plot.priority_score if strategy == "hybrid" else None,
                    "Priority level": plot.priority_level if strategy == "hybrid" else None,
                    "Required water (L)": plot.required_water_l,
                    "Allocated water (L)": plot.allocated_water_l,
                    "Water shortage (L)": plot.water_shortage_l,
                    "Soil moisture before (%)": plot.soil_moisture_before_pct,
                    "Soil moisture after (%)": plot.soil_moisture_after_pct,
                    "Unmet ET (L)": plot.unmet_evapotranspiration_mm * plot.plot_area_m2,
                    "Drainage (L)": plot.drainage_mm * plot.plot_area_m2,
                })
    return rows


def summary_rows(runs):
    result = []
    for strategy, run in runs.items():
        s = run["summary"]
        daily = daily_rows({strategy: run})
        result.append({
            "Strategy": LABELS[strategy],
            "Water supplied (L)": s["total_water_supplied_l"],
            "Required water (L)": s["total_required_water_l"],
            "Allocated water (L)": s["total_allocated_water_l"],
            "Water shortage (L)": s["total_water_shortage_l"],
            "Demand coverage (%)": s["demand_coverage_pct"],
            "Unused water across run (L)": s["total_water_supplied_l"] - s["total_allocated_water_l"],
            "Last-day remaining water (L)": s["remaining_water_l"],
            "Final soil moisture (%)": s["final_average_soil_moisture_pct"],
            "Unmet ET (L)": fsum(d["Unmet ET (L)"] for d in daily),
            "Drainage (L)": fsum(d["Drainage (L)"] for d in daily),
            "Effective irrigation (L)": fsum(d["Effective irrigation (L)"] for d in daily),
            "Effective rainfall (L)": fsum(d["Effective rainfall (L)"] for d in daily),
            "Evapotranspiration (L)": fsum(d["Evapotranspiration (L)"] for d in daily),
            "Irrigation loss (L)": fsum(d["Irrigation loss (L)"] for d in daily),
            "Rainfall loss (L)": fsum(d["Rainfall loss (L)"] for d in daily),
        })
    return result
