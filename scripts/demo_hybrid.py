
"""
Demonstration of the integrated hybrid AI pipeline.
"""

from modules.contracts import CropPlot

from modules.hybrid_pipeline import (
    HybridIrrigationPipeline
)


def main():

    print("=" * 90)
    print("SMART IRRIGATION SIMULATOR")
    print("HYBRID AI PIPELINE DEMONSTRATION")
    print("=" * 90)

    plots = [
        CropPlot(
            "P001", "Rice", 10.0,
            20.0, 0.0, 32.0, 70.0
        ),
        CropPlot(
            "P002", "Corn", 10.0,
            30.0, 0.0, 31.0, 65.0
        ),
        CropPlot(
            "P003", "Tomato", 10.0,
            25.0, 0.0, 30.0, 75.0
        ),
        CropPlot(
            "P004", "Chilli", 10.0,
            40.0, 0.0, 33.0, 60.0
        )
    ]

    available_water = 50.0

    print("\nLoading hybrid AI modules...")

    pipeline = HybridIrrigationPipeline()

    print("Neural Network: READY")
    print("Fuzzy Logic: READY")
    print("Genetic Algorithm: READY")

    result = pipeline.run(
        plots,
        available_water
    )

    predictions = {
        item.plot_id: item
        for item in result.predictions
    }

    decisions = {
        item.plot_id: item
        for item in result.decisions
    }

    allocations = {
        item.plot_id: item
        for item in result.allocations
    }

    print("\nHYBRID AI RESULTS")
    print("-" * 90)

    print(
        f"{'Plot':<8}"
        f"{'Crop':<12}"
        f"{'NN (L)':>12}"
        f"{'Priority':>12}"
        f"{'Level':>12}"
        f"{'Fuzzy (L)':>15}"
        f"{'GA (L)':>15}"
    )

    print("-" * 90)

    for plot in plots:

        prediction = predictions[plot.plot_id]
        decision = decisions[plot.plot_id]
        allocation = allocations[plot.plot_id]

        print(
            f"{plot.plot_id:<8}"
            f"{plot.crop_type:<12}"
            f"{prediction.predicted_water_l:>12.2f}"
            f"{decision.priority_score:>12.2f}"
            f"{decision.priority_level:>12}"
            f"{decision.recommended_water_l:>15.2f}"
            f"{allocation.allocated_water_l:>15.2f}"
        )

    print("\nWATER RESOURCE SUMMARY")
    print("-" * 90)

    print(
        f"Available water: "
        f"{result.available_water_l:.2f} L"
    )

    print(
        f"NN predicted demand: "
        f"{result.total_predicted_water_l:.2f} L"
    )

    print(
        f"Fuzzy recommended water: "
        f"{result.total_recommended_water_l:.2f} L"
    )

    print(
        f"GA allocated water: "
        f"{result.total_allocated_water_l:.2f} L"
    )

    print(
        f"Remaining water: "
        f"{result.remaining_water_l:.2f} L"
    )

    print(
        f"Recommended water shortage: "
        f"{result.water_shortage_l:.2f} L"
    )

    print(
        f"Recommendation coverage: "
        f"{result.demand_coverage_pct:.2f}%"
    )

    print("\nHybrid AI Pipeline Status: SUCCESS")
    print("=" * 90)


if __name__ == "__main__":
    main()