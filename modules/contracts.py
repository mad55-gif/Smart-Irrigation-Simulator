"""
Shared data structures for all project modules.
"""

from dataclasses import dataclass


@dataclass
class CropPlot:
    plot_id: str
    crop_type: str
    plot_area_m2: float
    soil_moisture_pct: float
    rainfall_mm: float
    temperature_c: float
    humidity_pct: float


@dataclass
class WaterPrediction:
    plot_id: str
    predicted_water_l: float


@dataclass
class IrrigationDecision:
    plot_id: str
    priority_score: float
    priority_level: str
    recommended_water_l: float


@dataclass
class WaterAllocation:
    plot_id: str
    allocated_water_l: float


@dataclass
class SimulationResult:
    plot_id: str
    crop_type: str
    predicted_water_l: float
    priority_score: float
    priority_level: str
    recommended_water_l: float
    allocated_water_l: float
    soil_moisture_before_pct: float
    soil_moisture_after_pct: float