"""
Demonstration of the three farming scenarios.

Water demand is calculated using an illustrative
irrigation depth of 5 mm/day.

This is not a Neural Network prediction.
"""

from config.scenario_config import get_available_scenarios
from modules.scenario_manager import ScenarioManager


def main():

    crop_types = [
        "Rice",
        "Corn",
        "Tomato",
        "Chilli"
    ]

    sample_irrigation_depth = 5.0

    print("=" * 65)
    print("SMART IRRIGATION SIMULATOR")
    print("FARMING SCENARIO DEMONSTRATION")
    print("=" * 65)

    for scenario_id in get_available_scenarios():

        manager = ScenarioManager(scenario_id)

        manager.create_equal_zones(crop_types)

        summary = manager.get_scenario_summary()

        water_required = manager.estimate_water_requirement(
            sample_irrigation_depth
        )

        available_water = summary["available_water_l"]

        water_shortage = max(
            0.0,
            water_required - available_water
        )

        coverage = (
            min(100.0, available_water / water_required * 100)
            if water_required > 0
            else 100.0
        )

        print("\n" + "=" * 65)

        print(
            f"SCENARIO: "
            f"{summary['scenario_name'].upper()}"
        )

        print("=" * 65)

        print(
            f"Total land area: "
            f"{summary['total_area_m2']:,.2f} m2"
        )

        print(
            f"Cultivated area: "
            f"{summary['cultivated_area_m2']:,.2f} m2"
        )

        print(
            f"Remaining land: "
            f"{summary['remaining_area_m2']:,.2f} m2"
        )

        print(
            f"Number of zones: "
            f"{summary['number_of_zones']}"
        )

        print("\nCROP ZONE CONFIGURATION")
        print("-" * 65)

        for plot in manager.get_crop_zones():

            zone_water = (
                plot.plot_area_m2
                * sample_irrigation_depth
            )

            print(
                f"{plot.plot_id} | "
                f"{plot.crop_type:<10} | "
                f"{plot.plot_area_m2:>10,.2f} m2 | "
                f"{zone_water:>12,.2f} L"
            )

        print("\nWATER REQUIREMENT SUMMARY")
        print("-" * 65)

        print(
            f"Sample irrigation depth: "
            f"{sample_irrigation_depth} mm/day"
        )

        print(
            f"Estimated water requirement: "
            f"{water_required:,.2f} L"
        )

        print(
            f"Available water: "
            f"{available_water:,.2f} L"
        )

        print(
            f"Water shortage: "
            f"{water_shortage:,.2f} L"
        )

        print(
            f"Potential demand coverage: "
            f"{coverage:.2f}%"
        )

        print("Scenario Status: SUCCESS")

    print("\n" + "=" * 65)
    print("ALL SCENARIOS EXECUTED SUCCESSFULLY")
    print("=" * 65)


if __name__ == "__main__":
    main()