"""
Multi-day simulation demonstration.

Tests all three farming scenarios using both
daily replenishment and finite reservoir modes.
"""

from config.scenario_config import get_available_scenarios

from modules.scenario_manager import ScenarioManager

from modules.multi_day_simulator import MultiDaySimulator


def main():

    crop_types = [
        "Rice",
        "Corn",
        "Tomato",
        "Chilli"
    ]

    simulation_days = 7

    rainfall_schedule = [
        0, 0, 0, 0, 0, 0, 0
    ]

    print("=" * 90)
    print("SMART IRRIGATION SIMULATOR")
    print("MULTI-DAY SIMULATION DEMONSTRATION")
    print("=" * 90)

    for scenario_id in get_available_scenarios():

        for supply_mode in ["daily", "finite"]:

            # Fresh scenario for each experiment.
            manager = ScenarioManager(scenario_id)

            manager.create_equal_zones(crop_types)

            engine = MultiDaySimulator(
                scenario_manager=manager,
                simulation_days=simulation_days,
                water_supply_mode=supply_mode
            )

            history = engine.run(
                rainfall_schedule=rainfall_schedule
            )

            print("\n" + "=" * 90)

            print(
                f"SCENARIO: "
                f"{manager.scenario_name.upper()}"
            )

            print(
                f"WATER SUPPLY MODE: "
                f"{supply_mode.upper()}"
            )

            print("=" * 90)

            print(
                f"{'Day':<5}"
                f"{'Demand (L)':>15}"
                f"{'Used (L)':>15}"
                f"{'Shortage (L)':>15}"
                f"{'Remaining (L)':>17}"
                f"{'Moisture (%)':>17}"
            )

            print("-" * 90)

            for result in history:

                print(
                    f"{result.day:<5}"
                    f"{result.required_water_l:>15,.2f}"
                    f"{result.allocated_water_l:>15,.2f}"
                    f"{result.water_shortage_l:>15,.2f}"
                    f"{result.remaining_water_l:>17,.2f}"
                    f"{result.average_soil_moisture_pct:>17.2f}"
                )

            summary = engine.get_summary()

            print("\nSIMULATION SUMMARY")
            print("-" * 90)

            print(
                f"Completed days: "
                f"{summary['completed_days']}"
            )

            print(
                f"Total water supplied: "
                f"{summary['total_water_supplied_l']:,.2f} L"
            )

            print(
                f"Total water required: "
                f"{summary['total_required_water_l']:,.2f} L"
            )

            print(
                f"Total water allocated: "
                f"{summary['total_allocated_water_l']:,.2f} L"
            )

            print(
                f"Total water shortage: "
                f"{summary['total_water_shortage_l']:,.2f} L"
            )

            print(
                f"Demand coverage: "
                f"{summary['demand_coverage_pct']:.2f}%"
            )

            print(
                f"Final average soil moisture: "
                f"{summary['final_average_soil_moisture_pct']:.2f}%"
            )

            print("Simulation Status: SUCCESS")

    print("\n" + "=" * 90)
    print("ALL SIX SIMULATION EXPERIMENTS COMPLETED")
    print("=" * 90)


if __name__ == "__main__":
    main()