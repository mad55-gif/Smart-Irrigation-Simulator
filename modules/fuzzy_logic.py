"""
Fuzzy Logic irrigation decision-making module (Module 4).

Evaluates current soil moisture (%) and area-normalised crop water demand
(mm/day) using a Mamdani fuzzy inference system built with scikit-fuzzy to
produce an IrrigationDecision (priority score, priority level, recommended
water volume in litres).
"""

from __future__ import annotations

import math
from typing import Optional, Sequence, Union

import numpy as np
import skfuzzy as fuzz
from skfuzzy import control as ctrl

from config.fuzzy_config import (
    DEFUZZIFICATION_METHOD,
    DEMAND_MM_MFS,
    DEMAND_MM_RANGE,
    FUZZY_RULES,
    PRIORITY_LEVEL_HIGH,
    PRIORITY_LEVEL_LOW,
    PRIORITY_LEVEL_MEDIUM,
    PRIORITY_LOW_MAX,
    PRIORITY_MAX_SCORE,
    PRIORITY_MEDIUM_MAX,
    PRIORITY_MIN_SCORE,
    PRIORITY_SCORE_MFS,
    PRIORITY_SCORE_RANGE,
    SOIL_MOISTURE_MFS,
    SOIL_MOISTURE_RANGE,
    WATER_FACTOR_MFS,
    WATER_FACTOR_RANGE,
)
from config.settings import (
    MAX_PERCENTAGE,
    MIN_PERCENTAGE,
    SUPPORTED_CROPS,
)
from modules.contracts import CropPlot, IrrigationDecision, WaterPrediction


def _build_universe(bounds: tuple[float, float, float]) -> np.ndarray:
    start, stop, step = bounds
    count = int(round((stop - start) / step)) + 1
    return np.linspace(start, stop, count)


def _attach_membership_functions(
    variable: Union[ctrl.Antecedent, ctrl.Consequent],
    definitions: dict[str, tuple[str, tuple[float, ...]]],
) -> None:
    for term, (shape, params) in definitions.items():
        if shape == "trapmf":
            variable[term] = fuzz.trapmf(variable.universe, list(params))
        elif shape == "trimf":
            variable[term] = fuzz.trimf(variable.universe, list(params))
        else:
            raise ValueError(f"Unsupported membership function shape: {shape}")


def _validate_finite_float(value: object, field_name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{field_name} must be a finite number.")
    numeric = float(value)
    if not math.isfinite(numeric):
        raise ValueError(f"{field_name} must be finite.")
    return numeric


def _validate_inputs(
    crop_plot: CropPlot,
    water_prediction: WaterPrediction,
) -> tuple[float, float, float]:
    """Validate contract inputs and return (soil_moisture_pct, predicted_water_l, plot_area_m2)."""
    if not isinstance(crop_plot, CropPlot):
        raise TypeError("crop_plot must be a CropPlot instance.")
    if not isinstance(water_prediction, WaterPrediction):
        raise TypeError("water_prediction must be a WaterPrediction instance.")

    if not isinstance(crop_plot.plot_id, str) or not crop_plot.plot_id.strip():
        raise ValueError("crop_plot.plot_id must be a non-empty string.")
    if not isinstance(water_prediction.plot_id, str) or not water_prediction.plot_id.strip():
        raise ValueError("water_prediction.plot_id must be a non-empty string.")
    if crop_plot.plot_id != water_prediction.plot_id:
        raise ValueError(
            f"Mismatched plot_id: '{crop_plot.plot_id}' != '{water_prediction.plot_id}'."
        )

    if crop_plot.crop_type not in SUPPORTED_CROPS:
        raise ValueError(f"Unsupported crop type: {crop_plot.crop_type}")

    plot_area_m2 = _validate_finite_float(crop_plot.plot_area_m2, "plot_area_m2")
    if plot_area_m2 <= 0.0:
        raise ValueError("plot_area_m2 must be greater than zero.")

    soil_moisture_pct = _validate_finite_float(
        crop_plot.soil_moisture_pct, "soil_moisture_pct"
    )
    if not (MIN_PERCENTAGE <= soil_moisture_pct <= MAX_PERCENTAGE):
        raise ValueError(
            f"soil_moisture_pct must be between {MIN_PERCENTAGE} and {MAX_PERCENTAGE}."
        )

    predicted_water_l = _validate_finite_float(
        water_prediction.predicted_water_l, "predicted_water_l"
    )
    if predicted_water_l < 0.0:
        raise ValueError("predicted_water_l cannot be negative.")

    return soil_moisture_pct, predicted_water_l, plot_area_m2


def classify_priority(priority_score: float) -> str:
    """Map a crisp priority score in [0, 100] to Low, Medium, or High."""
    score = _validate_finite_float(priority_score, "priority_score")
    if not (PRIORITY_MIN_SCORE <= score <= PRIORITY_MAX_SCORE):
        raise ValueError(
            f"priority_score must be between {PRIORITY_MIN_SCORE} and {PRIORITY_MAX_SCORE}."
        )

    if score < PRIORITY_LOW_MAX:
        return PRIORITY_LEVEL_LOW
    if score < PRIORITY_MEDIUM_MAX:
        return PRIORITY_LEVEL_MEDIUM
    return PRIORITY_LEVEL_HIGH


class FuzzyIrrigationController:
    """Reusable Mamdani fuzzy inference controller for irrigation decisions."""

    def __init__(self) -> None:
        self.soil_moisture = ctrl.Antecedent(
            _build_universe(SOIL_MOISTURE_RANGE), "soil_moisture_pct"
        )
        self.demand_mm = ctrl.Antecedent(
            _build_universe(DEMAND_MM_RANGE), "demand_mm"
        )
        self.priority_score = ctrl.Consequent(
            _build_universe(PRIORITY_SCORE_RANGE),
            "priority_score",
            defuzzify_method=DEFUZZIFICATION_METHOD,
        )
        self.water_factor = ctrl.Consequent(
            _build_universe(WATER_FACTOR_RANGE),
            "water_factor",
            defuzzify_method=DEFUZZIFICATION_METHOD,
        )

        _attach_membership_functions(self.soil_moisture, SOIL_MOISTURE_MFS)
        _attach_membership_functions(self.demand_mm, DEMAND_MM_MFS)
        _attach_membership_functions(self.priority_score, PRIORITY_SCORE_MFS)
        _attach_membership_functions(self.water_factor, WATER_FACTOR_MFS)

        rules = []
        for rule_id, soil_term, demand_term, priority_term, water_term in FUZZY_RULES:
            antecedent = self.soil_moisture[soil_term] & self.demand_mm[demand_term]
            rules.append(
                ctrl.Rule(
                    antecedent,
                    self.priority_score[priority_term],
                    label=f"{rule_id}_priority",
                )
            )
            rules.append(
                ctrl.Rule(
                    antecedent,
                    self.water_factor[water_term],
                    label=f"{rule_id}_water",
                )
            )

        self._control_system = ctrl.ControlSystem(rules)
        self._simulation = ctrl.ControlSystemSimulation(
            self._control_system,
            clip_to_bounds=True,
            cache=False,
        )
        self._demand_max = DEMAND_MM_RANGE[1]

    def _compute_fuzzy_outputs(
        self,
        soil_moisture_pct: float,
        demand_mm: float,
    ) -> tuple[float, float, float]:
        """Run fuzzification, inference, and centroid defuzzification."""
        clamped_demand = min(max(demand_mm, DEMAND_MM_RANGE[0]), self._demand_max)

        self._simulation.input["soil_moisture_pct"] = soil_moisture_pct
        self._simulation.input["demand_mm"] = clamped_demand
        self._simulation.compute()

        raw_priority = float(self._simulation.output["priority_score"])
        raw_water_factor = float(self._simulation.output["water_factor"])

        priority_score = min(max(raw_priority, PRIORITY_MIN_SCORE), PRIORITY_MAX_SCORE)
        water_factor = min(max(raw_water_factor, 0.0), 1.0)
        return clamped_demand, priority_score, water_factor

    def evaluate_with_details(
        self,
        crop_plot: CropPlot,
        water_prediction: WaterPrediction,
    ) -> dict[str, object]:
        """Evaluate a plot and return both the contract decision and fuzzy diagnostics."""
        soil_moisture_pct, predicted_water_l, plot_area_m2 = _validate_inputs(
            crop_plot, water_prediction
        )
        demand_mm = predicted_water_l / plot_area_m2

        clamped_demand, priority_score, water_factor = self._compute_fuzzy_outputs(
            soil_moisture_pct, demand_mm
        )
        priority_level = classify_priority(priority_score)

        recommended_water_l = (
            0.0 if predicted_water_l == 0.0 else water_factor * predicted_water_l
        )
        recommended_water_l = min(max(recommended_water_l, 0.0), predicted_water_l)

        decision = IrrigationDecision(
            plot_id=crop_plot.plot_id,
            priority_score=priority_score,
            priority_level=priority_level,
            recommended_water_l=recommended_water_l,
        )

        soil_memberships = {
            term: float(
                fuzz.interp_membership(
                    self.soil_moisture.universe,
                    self.soil_moisture[term].mf,
                    soil_moisture_pct,
                )
            )
            for term in SOIL_MOISTURE_MFS
        }
        demand_memberships = {
            term: float(
                fuzz.interp_membership(
                    self.demand_mm.universe,
                    self.demand_mm[term].mf,
                    clamped_demand,
                )
            )
            for term in DEMAND_MM_MFS
        }

        return {
            "decision": decision,
            "demand_mm": demand_mm,
            "clamped_demand_mm": clamped_demand,
            "water_factor": water_factor,
            "soil_memberships": soil_memberships,
            "demand_memberships": demand_memberships,
        }

    def evaluate(
        self,
        crop_plot: CropPlot,
        water_prediction: WaterPrediction,
    ) -> IrrigationDecision:
        """Evaluate a single plot and return an IrrigationDecision."""
        return self.evaluate_with_details(crop_plot, water_prediction)["decision"]

    def evaluate_all_plots(
        self,
        crop_plots: Sequence[CropPlot],
        water_predictions: Sequence[WaterPrediction],
    ) -> list[IrrigationDecision]:
        """Evaluate multiple plots matched by plot_id, preserving crop_plots order."""
        if len(crop_plots) != len(water_predictions):
            raise ValueError(
                "crop_plots and water_predictions must have the same length."
            )

        predictions_by_id: dict[str, WaterPrediction] = {}
        for prediction in water_predictions:
            if not isinstance(prediction, WaterPrediction):
                raise TypeError(
                    "All items in water_predictions must be WaterPrediction instances."
                )
            if not isinstance(prediction.plot_id, str) or not prediction.plot_id.strip():
                raise ValueError("water_prediction.plot_id must be a non-empty string.")
            if prediction.plot_id in predictions_by_id:
                raise ValueError(
                    f"Duplicate plot_id in water_predictions: {prediction.plot_id}"
                )
            predictions_by_id[prediction.plot_id] = prediction

        seen_plot_ids: set[str] = set()
        decisions: list[IrrigationDecision] = []
        for plot in crop_plots:
            if not isinstance(plot, CropPlot):
                raise TypeError(
                    "All items in crop_plots must be CropPlot instances."
                )
            if not isinstance(plot.plot_id, str) or not plot.plot_id.strip():
                raise ValueError("crop_plot.plot_id must be a non-empty string.")
            if plot.plot_id in seen_plot_ids:
                raise ValueError(f"Duplicate plot_id in crop_plots: {plot.plot_id}")
            if plot.plot_id not in predictions_by_id:
                raise ValueError(f"Missing water prediction for plot_id: {plot.plot_id}")

            seen_plot_ids.add(plot.plot_id)
            decisions.append(self.evaluate(plot, predictions_by_id[plot.plot_id]))

        return decisions


_DEFAULT_CONTROLLER: Optional[FuzzyIrrigationController] = None


def _get_default_controller() -> FuzzyIrrigationController:
    global _DEFAULT_CONTROLLER
    if _DEFAULT_CONTROLLER is None:
        _DEFAULT_CONTROLLER = FuzzyIrrigationController()
    return _DEFAULT_CONTROLLER


def evaluate_irrigation_decision(
    crop_plot: CropPlot,
    water_prediction: WaterPrediction,
) -> IrrigationDecision:
    """Module-level helper matching the shared contract signature."""
    return _get_default_controller().evaluate(crop_plot, water_prediction)


def evaluate_all_plots(
    crop_plots: Sequence[CropPlot],
    water_predictions: Sequence[WaterPrediction],
) -> list[IrrigationDecision]:
    """Module-level helper to evaluate a list of plots matched by plot_id."""
    return _get_default_controller().evaluate_all_plots(crop_plots, water_predictions)