"""Transparent baseline simulator used by the dashboard demo.

Replace the heuristic prediction/allocation functions with trained model
inference when the project model pipeline is connected.
"""
import numpy as np
import pandas as pd

CROP_FACTORS = {
    "Rice": 1.15, "Maize": 1.00, "Tomato": 1.10,
    "Chilli": 0.95, "Lettuce": 0.85, "Watermelon": 1.05
}

def run_demo_simulation(config):
    days = int(config["duration"])
    area = float(config["area"])
    supply = float(config["water_supply"])
    crop = config["crop"]
    temp = float(config["temperature"])
    humidity = float(config["humidity"])
    rainfall = float(config["rainfall"])
    initial_moisture = float(config["soil_moisture"])

    crop_factor = CROP_FACTORS.get(crop, 1.0)
    rows = []
    moisture = initial_moisture
    for day in range(1, days + 1):
        daily_demand = area * 4.2 * crop_factor * max(0.65, 1 + (temp - 28) * 0.018)
        rain_effect = rainfall * 0.12
        predicted_need = max(0.0, daily_demand - rain_effect)
        moisture = min(95.0, max(15.0, moisture + rainfall * 0.10 - predicted_need / max(area, 0.1) * 0.55))
        # Baseline rule-based recommendation for this standalone dashboard.
        irrigation = predicted_need if moisture < 55 else predicted_need * 0.65
        irrigation = min(irrigation, supply / days if days else supply)
        conventional = min(daily_demand, supply / days if days else supply)
        rows.append({
            "Day": day,
            "Predicted demand (L)": round(predicted_need, 2),
            "Hybrid allocation (L)": round(irrigation, 2),
            "Conventional allocation (L)": round(conventional, 2),
            "Soil moisture (%)": round(moisture, 2),
            "Rainfall (mm)": rainfall
        })
    df = pd.DataFrame(rows)
    hybrid_total = float(df["Hybrid allocation (L)"].sum())
    conventional_total = float(df["Conventional allocation (L)"].sum())
    savings = max(0.0, (conventional_total - hybrid_total) / conventional_total * 100) if conventional_total else 0.0
    return {
        "daily": df,
        "hybrid_total": hybrid_total,
        "conventional_total": conventional_total,
        "savings_pct": savings,
        "average_moisture": float(df["Soil moisture (%)"].mean()),
        "crop": crop,
        "area": area,
        "duration": days,
        "water_supply": supply,
        "temperature": temp,
        "humidity": humidity,
        "rainfall": rainfall,
    }
