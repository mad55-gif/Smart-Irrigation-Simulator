import pytest

from modules.scenario_manager import ScenarioManager
from modules.multi_day_simulator import MultiDaySimulator


def create_engine(
    scenario="backyard",
    days=7,
    mode="daily"
):

    manager = ScenarioManager(scenario)

    manager.create_equal_zones([
        "Rice",
        "Corn",
        "Tomato",
        "Chilli"
    ])

    return MultiDaySimulator(
        scenario_manager=manager,
        simulation_days=days,
        water_supply_mode=mode
    )


def test_initialisation():

    engine = create_engine()

    assert engine.current_day == 0
    assert engine.simulation_days == 7


def test_invalid_duration():

    with pytest.raises(ValueError):
        create_engine(days=0)


def test_excessive_duration():

    with pytest.raises(ValueError):
        create_engine(days=366)


def test_invalid_supply_mode():

    with pytest.raises(ValueError):
        create_engine(mode="invalid")


def test_empty_scenario():

    manager = ScenarioManager("backyard")

    with pytest.raises(ValueError):
        MultiDaySimulator(manager)


def test_single_day():

    engine = create_engine()

    result = engine.simulate_day()

    assert result.day == 1
    assert engine.current_day == 1


def test_seven_day_simulation():

    engine = create_engine()

    history = engine.run()

    assert len(history) == 7
    assert engine.current_day == 7


def test_fourteen_day_simulation():

    engine = create_engine(days=14)

    assert len(engine.run()) == 14


def test_thirty_day_simulation():

    engine = create_engine(days=30)

    assert len(engine.run()) == 30


def test_daily_water_replenishment():

    engine = create_engine()

    engine.run()

    summary = engine.get_summary()

    assert summary["total_allocated_water_l"] == 700


def test_finite_reservoir():

    engine = create_engine(mode="finite")

    engine.run()

    summary = engine.get_summary()

    assert summary["total_allocated_water_l"] == 100

    assert summary["remaining_water_l"] == 0


def test_reservoir_depletion():

    engine = create_engine(mode="finite")

    first = engine.simulate_day()

    second = engine.simulate_day()

    assert first.allocated_water_l == 100

    assert second.allocated_water_l == 0


def test_medium_water_shortage():

    engine = create_engine(scenario="medium")

    engine.run()

    summary = engine.get_summary()

    assert summary["total_water_shortage_l"] == 3500


def test_large_water_shortage():

    engine = create_engine(scenario="large")

    engine.run()

    summary = engine.get_summary()

    assert summary["total_water_shortage_l"] == 70000


def test_soil_moisture_persistence():

    engine = create_engine()

    first = engine.simulate_day()

    second = engine.simulate_day()

    assert (
        first.plot_results[0].soil_moisture_after_pct
        ==
        second.plot_results[0].soil_moisture_before_pct
    )


def test_history_preservation():

    engine = create_engine()

    first = engine.simulate_day()

    original = (
        first.plot_results[0]
        .soil_moisture_after_pct
    )

    engine.simulate_day()

    assert (
        first.plot_results[0]
        .soil_moisture_after_pct
        == original
    )


def test_rainfall_schedule():

    engine = create_engine(days=3)

    history = engine.run(
        rainfall_schedule=[0, 10, 0]
    )

    assert history[1].plot_results[0].rainfall_mm == 10


def test_invalid_rainfall_schedule():

    engine = create_engine(days=3)

    with pytest.raises(ValueError):
        engine.run(rainfall_schedule=[0, 10])

    assert engine.current_day == 0


def test_negative_rainfall():

    engine = create_engine()

    with pytest.raises(ValueError):
        engine.simulate_day(rainfall_mm=-5)

    assert engine.current_day == 0


def test_simulation_duration_limit():

    engine = create_engine(days=1)

    engine.run()

    with pytest.raises(ValueError):
        engine.simulate_day()


def test_daily_water_conservation():

    engine = create_engine(scenario="medium")

    history = engine.run()

    for result in history:

        assert result.available_water_l == pytest.approx(
            result.allocated_water_l
            + result.remaining_water_l
        )


def test_cumulative_water_conservation():

    engine = create_engine(mode="finite")

    engine.run()

    summary = engine.get_summary()

    assert summary["total_water_supplied_l"] == pytest.approx(
        summary["total_allocated_water_l"]
        + summary["remaining_water_l"]
    )


def test_demand_coverage():

    engine = create_engine(scenario="medium")

    engine.run()

    summary = engine.get_summary()

    assert summary["demand_coverage_pct"] == pytest.approx(
        80
    )


def test_backyard_final_moisture():

    engine = create_engine()

    engine.run()

    summary = engine.get_summary()

    assert (
        summary["final_average_soil_moisture_pct"]
        == pytest.approx(31.1666666667)
    )


def test_finite_final_moisture():

    engine = create_engine(mode="finite")

    engine.run()

    summary = engine.get_summary()

    assert (
        summary["final_average_soil_moisture_pct"]
        == pytest.approx(22.1666666667)
    )


def test_invalid_day_preserves_state():

    engine = create_engine()

    initial_water = engine.simulator.remaining_water_l

    initial_moisture = (
        engine.manager.get_crop_zones()[0]
        .soil_moisture_pct
    )

    with pytest.raises(ValueError):

        engine.simulate_day(
            evapotranspiration_mm=-1
        )

    assert engine.current_day == 0

    assert (
        engine.simulator.remaining_water_l
        == initial_water
    )

    assert (
        engine.manager.get_crop_zones()[0]
        .soil_moisture_pct
        == initial_moisture
    )