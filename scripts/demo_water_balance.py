"""
Demonstrate soil water balance across all three
farming scenarios using temporary water allocations.

No AI algorithms are used in this demonstration.
"""

from config.scenario_config import get_available_scenarios
from modules.scenario_manager import ScenarioManager
from modules.water_balance import SoilWaterBalance


def main():

    model = SoilWaterBalance()

    crop_types = [
        "Rice",
        "Corn",
        "Tomato",
        "Chilli"
    ]

    sample_depth_mm = 5.0

    print("=" * 80)
    print("SMART IRRIGATION SIMULATOR")
    print("SOIL WATER BALANCE DEMONSTRATION")
    print("=" * 80)

    for scenario_id in get_available_scenarios():

        manager = ScenarioManager(scenario_id)

        manager.create_equal_zones(crop_types)

        plots = manager.get_crop_zones()

        total_required = (
            manager.estimate_water_requirement(
                sample_depth_mm
            )
        )

        available_water = manager.available_water_l

        # Temporary proportional allocation.
        # Replace with Genetic Algorithm later.

        allocation_ratio = min(
            1.0,
            available_water / total_required
        )

        print("\n" + "=" * 80)

        print(
            f"SCENARIO: "
            f"{manager.scenario_name.upper()}"
        )

        print("=" * 80)

        print(
            f"Total land: "
            f"{manager.total_area_m2:,.2f} m2"
        )

        print(
            f"Available water: "
            f"{available_water:,.2f} L"
        )

        print(
            f"Required water: "
            f"{total_required:,.2f} L"
        )

        for plot in plots:

            required_water = (
                sample_depth_mm
                * plot.plot_area_m2
            )

            allocated_water = min(
                required_water * allocation_ratio,
                manager.simulator.remaining_water_l
            )

            result = model.calculate(
                soil_moisture_pct=plot.soil_moisture_pct,
                rainfall_mm=plot.rainfall_mm,
                irrigation_l=allocated_water,
                plot_area_m2=plot.plot_area_m2
            )

            manager.simulator.consume_water(
                allocated_water
            )

            print("\n" + "-" * 80)

            print(
                f"Plot: {plot.plot_id} "
                f"({plot.crop_type})"
            )

            print(
                f"Plot area: "
                f"{plot.plot_area_m2:,.2f} m2"
            )

            print(
                f"Required water: "
                f"{required_water:,.2f} L"
            )

            print(
                f"Allocated water: "
                f"{allocated_water:,.2f} L"
            )

            print(
                f"Irrigation depth: "
                f"{result.irrigation_mm:.2f} mm"
            )

            print(
                f"Effective irrigation: "
                f"{result.effective_irrigation_mm:.2f} mm"
            )

            print(
                f"Initial soil moisture: "
                f"{result.soil_moisture_before_pct:.2f}%"
            )

            print(
                f"Final soil moisture: "
                f"{result.soil_moisture_after_pct:.2f}%"
            )

            print(
                f"Moisture change: "
                f"{result.moisture_change_pct:+.2f} pp"
            )

            print(
                f"Drainage: "
                f"{result.drainage_mm:.2f} mm"
            )

        summary = manager.get_scenario_summary()

        print("\n" + "-" * 80)
        print("WATER RESOURCE SUMMARY")

        print(
            f"Total water used: "
            f"{summary['used_water_l']:,.2f} L"
        )

        print(
            f"Remaining water: "
            f"{summary['remaining_water_l']:,.2f} L"
        )

        print("Scenario Status: SUCCESS")

    print("\n" + "=" * 80)
    print("ALL WATER BALANCE SIMULATIONS COMPLETED")
    print("=" * 80)


if __name__ == "__main__":
    main()