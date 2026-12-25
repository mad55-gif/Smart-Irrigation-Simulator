
"""
Compare conventional and hybrid AI irrigation
under identical environmental conditions.
"""

from modules.scenario_manager import ScenarioManager
from modules.multi_day_simulator import MultiDaySimulator
from modules.hybrid_pipeline import HybridIrrigationPipeline


def main():

    print("=" * 90)
    print("SMART IRRIGATION SIMULATOR")
    print("CONVENTIONAL VS HYBRID AI")
    print("=" * 90)

    print("\nLoading hybrid AI pipeline...")

    pipeline = HybridIrrigationPipeline()

    rainfall_schedule = [
        0, 0, 5, 0, 10, 0, 0
    ]

    summaries = {}

    for strategy in ["conventional", "hybrid"]:

        # Fresh initial conditions for each strategy.
        manager = ScenarioManager("backyard")

        manager.create_equal_zones([
            "Rice",
            "Corn",
            "Tomato",
            "Chilli"
        ])

        engine = MultiDaySimulator(
            scenario_manager=manager,
            simulation_days=7,
            water_supply_mode="daily",
            irrigation_strategy=strategy,
            hybrid_pipeline=pipeline
        )

        history = engine.run(
            rainfall_schedule=rainfall_schedule
        )

        print("\n" + "=" * 90)
        print(f"STRATEGY: {strategy.upper()}")
        print("=" * 90)

        print(
            f"{'Day':<6}"
            f"{'Rain (mm)':>12}"
            f"{'Demand (L)':>15}"
            f"{'Used (L)':>15}"
            f"{'Shortage (L)':>15}"
            f"{'Moisture (%)':>17}"
        )

        print("-" * 90)

        for result in history:

            rainfall = (
                result.plot_results[0].rainfall_mm
            )

            print(
                f"{result.day:<6}"
                f"{rainfall:>12.2f}"
                f"{result.required_water_l:>15.2f}"
                f"{result.allocated_water_l:>15.2f}"
                f"{result.water_shortage_l:>15.2f}"
                f"{result.average_soil_moisture_pct:>17.2f}"
            )

        summaries[strategy] = engine.get_summary()

    conventional = summaries["conventional"]
    hybrid = summaries["hybrid"]

    conventional_used = (
        conventional["total_allocated_water_l"]
    )

    hybrid_used = (
        hybrid["total_allocated_water_l"]
    )

    water_saved = conventional_used - hybrid_used

    water_saving_pct = (
        water_saved / conventional_used * 100
        if conventional_used > 0
        else None
    )

    moisture_difference = (
        hybrid["final_average_soil_moisture_pct"]
        - conventional["final_average_soil_moisture_pct"]
    )

    print("\n" + "=" * 90)
    print("CONVENTIONAL VS HYBRID AI COMPARISON")
    print("=" * 90)

    print(
        f"{'Metric':<40}"
        f"{'Conventional':>20}"
        f"{'Hybrid AI':>20}"
    )

    metrics = [
        (
            "Total water supplied (L)",
            "total_water_supplied_l"
        ),
        (
            "Total strategy demand (L)",
            "total_required_water_l"
        ),
        (
            "Total water allocated (L)",
            "total_allocated_water_l"
        ),
        (
            "Total strategy shortage (L)",
            "total_water_shortage_l"
        ),
        (
            "Strategy demand coverage (%)",
            "demand_coverage_pct"
        ),
        (
            "Final average soil moisture (%)",
            "final_average_soil_moisture_pct"
        )
    ]

    for label, key in metrics:

        print(
            f"{label:<40}"
            f"{conventional[key]:>20.2f}"
            f"{hybrid[key]:>20.2f}"
        )

    print("-" * 90)

    print(
        f"Water saved: {water_saved:.2f} L"
    )

    if water_saving_pct is not None:
        print(
            f"Water saving percentage: "
            f"{water_saving_pct:.2f}%"
        )
    else:
        print("Water saving percentage: N/A")

    print(
        f"Soil moisture difference: "
        f"{moisture_difference:+.2f} percentage points"
    )

    print(
        "\nNote: Demand coverage uses each strategy's "
        "own demand definition."
    )

    print(
        "Water savings must be interpreted together "
        "with soil moisture and crop water satisfaction."
    )

    print("\nComparison Status: SUCCESS")


if __name__ == "__main__":
    main()