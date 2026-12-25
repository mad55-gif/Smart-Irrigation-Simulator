
"""
Integration tests for multi-day hybrid irrigation.
"""

from dataclasses import replace

import pytest

from modules.scenario_manager import ScenarioManager
from modules.multi_day_simulator import MultiDaySimulator
from modules.hybrid_pipeline import HybridIrrigationPipeline


@pytest.fixture(scope="module")
def pipeline():
    return HybridIrrigationPipeline()


def create_engine(
    pipeline,
    scenario="backyard",
    days=3,
    supply_mode="daily",
    strategy="hybrid"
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
        water_supply_mode=supply_mode,
        irrigation_strategy=strategy,
        hybrid_pipeline=pipeline
    )


def test_hybrid_single_day(pipeline):
    engine = create_engine(pipeline)
    result = engine.simulate_day()

    assert result.day == 1
    assert result.irrigation_strategy == "hybrid"
    assert len(result.plot_results) == 4


def test_hybrid_multiple_days(pipeline):
    engine = create_engine(pipeline, days=3)
    history = engine.run()

    assert len(history) == 3
    assert engine.current_day == 3


def test_hybrid_daily_water_constraint(pipeline):
    engine = create_engine(pipeline)

    for result in engine.run():
        assert result.allocated_water_l <= (
            result.available_water_l + 1e-6
        )
        assert result.remaining_water_l >= 0


def test_hybrid_finite_reservoir(pipeline):
    engine = create_engine(
        pipeline,
        supply_mode="finite"
    )

    engine.run()
    summary = engine.get_summary()

    assert summary["total_allocated_water_l"] <= (
        summary["total_water_supplied_l"] + 1e-6
    )

    assert summary["total_water_supplied_l"] == pytest.approx(
        summary["total_allocated_water_l"]
        + summary["remaining_water_l"]
    )


def test_hybrid_soil_moisture_persistence(pipeline):
    engine = create_engine(pipeline)

    first = engine.simulate_day()
    second = engine.simulate_day()

    first_results = {
        plot.plot_id: plot
        for plot in first.plot_results
    }

    for plot in second.plot_results:
        assert plot.soil_moisture_before_pct == pytest.approx(
            first_results[plot.plot_id]
            .soil_moisture_after_pct
        )


def test_hybrid_rainfall_schedule(pipeline):
    engine = create_engine(pipeline)

    history = engine.run(
        rainfall_schedule=[0, 10, 0]
    )

    for plot in history[1].plot_results:
        assert plot.rainfall_mm == 10

    for plot in history[2].plot_results:
        assert plot.rainfall_mm == 0


def test_rainfall_reaches_neural_network(pipeline):
    engine = create_engine(pipeline, days=1)

    plots = engine.manager.get_crop_zones()

    expected = pipeline.run(
        [
            replace(plot, rainfall_mm=10)
            for plot in plots
        ],
        engine.simulator.available_water_l
    )

    result = engine.simulate_day(rainfall_mm=10)

    assert result.total_predicted_water_l == pytest.approx(
        expected.total_predicted_water_l
    )


def test_hybrid_ai_output_fields(pipeline):
    engine = create_engine(pipeline)
    result = engine.simulate_day()

    for plot in result.plot_results:
        assert plot.predicted_water_l >= 0
        assert plot.recommended_water_l >= 0
        assert 0 <= plot.priority_score <= 100

        assert plot.priority_level in (
            "Low",
            "Medium",
            "High"
        )

        assert plot.irrigation_strategy == "hybrid"

        assert plot.allocated_water_l <= (
            plot.recommended_water_l + 1e-6
        )


def test_hybrid_water_conservation(pipeline):
    engine = create_engine(pipeline)

    for result in engine.run():
        assert result.available_water_l == pytest.approx(
            result.allocated_water_l
            + result.remaining_water_l
        )


def test_hybrid_soil_moisture_range(pipeline):
    engine = create_engine(pipeline)

    for result in engine.run():
        for plot in result.plot_results:
            assert 0 <= plot.soil_moisture_after_pct <= 100


def test_invalid_strategy(pipeline):
    with pytest.raises(ValueError):
        create_engine(
            pipeline,
            strategy="invalid"
        )


def test_conventional_strategy(pipeline):
    engine = create_engine(
        pipeline,
        strategy="conventional"
    )

    result = engine.simulate_day()

    assert result.irrigation_strategy == "conventional"

    assert result.required_water_l == pytest.approx(
        100.0
    )


def test_hybrid_summary(pipeline):
    engine = create_engine(pipeline)
    engine.run()

    summary = engine.get_summary()

    assert summary["completed_days"] == 3
    assert summary["irrigation_strategy"] == "hybrid"
    assert summary["total_predicted_water_l"] >= 0
    assert summary["total_recommended_water_l"] >= 0

    assert 0 <= summary["demand_coverage_pct"] <= 100.000001


@pytest.mark.parametrize(
    "scenario",
    ["backyard", "medium", "large"]
)
def test_all_farming_scenarios(pipeline, scenario):
    engine = create_engine(
        pipeline,
        scenario=scenario,
        days=1
    )

    result = engine.simulate_day()

    assert len(result.plot_results) == 4

    assert result.allocated_water_l <= (
        result.available_water_l + 1e-6
    )