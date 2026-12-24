"""
Smart Irrigation Simulator - Initial Engine Test.
"""

from modules.contracts import CropPlot
from modules.simulator import EnvironmentalSimulator


def main():

    print("=" * 65)
    print("SMART IRRIGATION SIMULATOR")
    print("Environmental Simulation Engine")
    print("=" * 65)

    simulator = EnvironmentalSimulator(
        available_water_l=100.0
    )

    sample_plots = [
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

    for plot in sample_plots:
        simulator.add_plot(plot)

    print("\nREGISTERED CROP PLOTS")
    print("-" * 65)

    for plot in simulator.get_all_plots():

        print(f"Plot ID: {plot.plot_id}")
        print(f"Crop Type: {plot.crop_type}")
        print(f"Plot Area: {plot.plot_area_m2} m2")
        print(f"Soil Moisture: {plot.soil_moisture_pct}%")
        print(f"Temperature: {plot.temperature_c} C")
        print(f"Humidity: {plot.humidity_pct}%")
        print(f"Rainfall: {plot.rainfall_mm} mm")
        print("-" * 65)

    print(f"Total Plots: {len(simulator.get_all_plots())}")
    print(f"Total Area: {simulator.get_total_plot_area()} m2")

    # Temporary water allocation for testing only.
    # These are not AI-generated recommendations.
    sample_allocations = {
        "P001": 45.0,
        "P002": 15.0,
        "P003": 35.0,
        "P004": 5.0
    }

    print("\nSAMPLE WATER ALLOCATION")
    print("-" * 65)

    for plot_id, amount in sample_allocations.items():

        simulator.consume_water(amount)

        plot = simulator.get_plot(plot_id)

        print(
            f"{plot_id} - {plot.crop_type}: "
            f"{amount} L"
        )

    summary = simulator.get_water_summary()

    print("\nWATER RESOURCE SUMMARY")
    print("-" * 65)

    print(f"Available Water: {summary['available_water_l']} L")
    print(f"Used Water: {summary['used_water_l']} L")
    print(f"Remaining Water: {summary['remaining_water_l']} L")

    print("\nSimulation Status: SUCCESS")
    print("=" * 65)


if __name__ == "__main__":
    main()