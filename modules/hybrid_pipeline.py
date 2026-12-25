
"""
Hybrid Computational Intelligence Pipeline.

Integrates:
1. Neural Network - water demand prediction.
2. Fuzzy Logic - irrigation decision making.
3. Genetic Algorithm - water allocation optimisation.
"""

from dataclasses import dataclass
from pathlib import Path
from math import isfinite, fsum
from typing import Sequence

import joblib
import tensorflow as tf

from modules.contracts import (
    CropPlot,
    WaterPrediction,
    IrrigationDecision,
    WaterAllocation
)

from modules.neural_network import predict_water

from modules.fuzzy_logic import (
    FuzzyIrrigationController
)

from modules.genetic_algorithm import (
    GeneticWaterAllocator,
    GAConfig,
    OptimizationResult
)


PROJECT_ROOT = Path(__file__).resolve().parent.parent

DEFAULT_MODEL_PATH = (
    PROJECT_ROOT / "models" / "water_prediction.keras"
)

DEFAULT_PREPROCESSOR_PATH = (
    PROJECT_ROOT / "models" / "water_preprocessor.joblib"
)


@dataclass(frozen=True)
class HybridPipelineResult:

    predictions: tuple[WaterPrediction, ...]
    decisions: tuple[IrrigationDecision, ...]
    allocations: tuple[WaterAllocation, ...]

    available_water_l: float
    total_predicted_water_l: float
    total_recommended_water_l: float
    total_allocated_water_l: float
    remaining_water_l: float
    water_shortage_l: float
    demand_coverage_pct: float
    ga_optimization: OptimizationResult | None = None


class HybridIrrigationPipeline:

    def __init__(
        self,
        model_path=DEFAULT_MODEL_PATH,
        preprocessor_path=DEFAULT_PREPROCESSOR_PATH,
        ga_config=None
    ):

        model_path = Path(model_path)
        preprocessor_path = Path(preprocessor_path)

        if not model_path.is_file():
            raise FileNotFoundError(
                f"Neural network model not found: {model_path}"
            )

        if not preprocessor_path.is_file():
            raise FileNotFoundError(
                f"Preprocessor not found: {preprocessor_path}"
            )

        # Load trained model once.
        self.model = tf.keras.models.load_model(
            model_path,
            compile=False
        )

        # Load trusted project preprocessing artifact.
        self.preprocessor = joblib.load(
            preprocessor_path
        )

        self.fuzzy_controller = (
            FuzzyIrrigationController()
        )

        self.genetic_allocator = GeneticWaterAllocator(
            config=ga_config if ga_config is not None
            else GAConfig()
        )

    @staticmethod
    def _validate_outputs(items, expected_ids, field):

        actual_ids = [item.plot_id for item in items]

        if (
            len(actual_ids) != len(expected_ids)
            or set(actual_ids) != expected_ids
        ):
            raise RuntimeError(
                "Module returned missing or duplicate plot IDs."
            )

        for item in items:

            value = getattr(item, field)

            if not isfinite(value) or value < 0:
                raise RuntimeError(
                    f"Invalid {field} for plot {item.plot_id}."
                )

    def run(
        self,
        plots: Sequence[CropPlot],
        available_water_l: float
    ) -> HybridPipelineResult:

        plots = list(plots)

        if not plots:
            raise ValueError(
                "At least one crop plot is required."
            )

        if (
            not isfinite(available_water_l)
            or available_water_l < 0
        ):
            raise ValueError(
                "Available water must be finite and non-negative."
            )

        plot_ids = [plot.plot_id for plot in plots]

        if len(plot_ids) != len(set(plot_ids)):
            raise ValueError(
                "Duplicate plot IDs are not allowed."
            )

        expected_ids = set(plot_ids)

        # Stage 1: Neural Network prediction.
        predictions = [
            predict_water(
                self.model,
                self.preprocessor,
                plot
            )
            for plot in plots
        ]

        self._validate_outputs(
            predictions,
            expected_ids,
            "predicted_water_l"
        )

        # Stage 2: Fuzzy Logic decision making.
        decisions = (
            self.fuzzy_controller.evaluate_all_plots(
                plots,
                predictions
            )
        )

        self._validate_outputs(
            decisions,
            expected_ids,
            "recommended_water_l"
        )

        # Stage 3: Genetic Algorithm optimisation.
        ga_optimization = self.genetic_allocator.optimize_with_details(
        decisions,
        available_water_l
        )

        allocations = list(ga_optimization.allocations)

        self._validate_outputs(
            allocations,
            expected_ids,
            "allocated_water_l"
        )

        # Validate individual allocation constraints.
        recommendation_map = {
            decision.plot_id: decision.recommended_water_l
            for decision in decisions
        }

        for allocation in allocations:

            recommended = recommendation_map[
                allocation.plot_id
            ]

            if allocation.allocated_water_l > recommended + 1e-6:
                raise RuntimeError(
                    f"Allocation exceeds recommendation "
                    f"for plot {allocation.plot_id}."
                )

        # Stage 4: Calculate summary metrics.
        total_predicted = fsum(
            item.predicted_water_l
            for item in predictions
        )

        total_recommended = fsum(
            item.recommended_water_l
            for item in decisions
        )

        total_allocated = fsum(
            item.allocated_water_l
            for item in allocations
        )

        if total_allocated > available_water_l + 1e-6:
            raise RuntimeError(
                "Allocation exceeds available water supply."
            )

        remaining_water = max(
            0.0,
            available_water_l - total_allocated
        )

        shortage = max(
            0.0,
            total_recommended - total_allocated
        )

        coverage = (
            total_allocated / total_recommended * 100
            if total_recommended > 0
            else 100.0
        )

        return HybridPipelineResult(
            predictions=tuple(predictions),
            decisions=tuple(decisions),
            allocations=tuple(allocations),
            available_water_l=available_water_l,
            total_predicted_water_l=total_predicted,
            total_recommended_water_l=total_recommended,
            total_allocated_water_l=total_allocated,
            remaining_water_l=remaining_water,
            water_shortage_l=shortage,
            ga_optimization=ga_optimization,
            demand_coverage_pct=coverage
        )