import pytest

from modules.contracts import CropPlot
from modules.simulator import EnvironmentalSimulator


def create_sample_plot():
    return CropPlot(
        "P001", "Corn", 10.0,
        25.0, 0.0, 32.0, 70.0
    )


def test_add_plot():

    simulator = EnvironmentalSimulator(100)
    simulator.add_plot(create_sample_plot())

    assert len(simulator.get_all_plots()) == 1


def test_duplicate_plot():

    simulator = EnvironmentalSimulator(100)
    plot = create_sample_plot()

    simulator.add_plot(plot)

    with pytest.raises(ValueError):
        simulator.add_plot(plot)


def test_remove_plot():

    simulator = EnvironmentalSimulator(100)
    simulator.add_plot(create_sample_plot())
    simulator.remove_plot("P001")

    assert len(simulator.get_all_plots()) == 0


def test_invalid_soil_moisture():

    simulator = EnvironmentalSimulator(100)
    plot = create_sample_plot()

    plot.soil_moisture_pct = 120

    with pytest.raises(ValueError):
        simulator.add_plot(plot)


def test_water_conversion():

    assert EnvironmentalSimulator.mm_to_litres(5, 10) == 50


def test_reverse_conversion():

    assert EnvironmentalSimulator.litres_to_mm(50, 10) == 5


def test_water_consumption():

    simulator = EnvironmentalSimulator(100)
    simulator.consume_water(40)

    assert simulator.remaining_water_l == 60


def test_insufficient_water():

    simulator = EnvironmentalSimulator(100)

    with pytest.raises(ValueError):
        simulator.consume_water(150)


def test_total_plot_area():

    simulator = EnvironmentalSimulator(100)
    simulator.add_plot(create_sample_plot())

    assert simulator.get_total_plot_area() == 10


def test_reset_water():

    simulator = EnvironmentalSimulator(100)
    simulator.consume_water(40)
    simulator.reset_water_supply()

    assert simulator.remaining_water_l == 100