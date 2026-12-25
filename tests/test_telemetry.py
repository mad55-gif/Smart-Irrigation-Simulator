
"""
Tests for GA optimisation telemetry and
additional soil water balance metrics.
"""

from math import isfinite

import pytest

from modules.hybrid_pipeline import HybridIrrigationPipeline
from modules.scenario_manager import ScenarioManager
from modules.multi_day_simulator import MultiDaySimulator


@pytest.fixture(scope="module")
def pipeline():
    return HybridIrrigationPipeline()


def create_manager(available_water_l=100.0):
    manager = ScenarioManager(
        "backyard",
        available_water_l=available_water_l
    )

    manager.create_equal_zones(
        ["Rice", "Corn", "Tomato", "Chilli"]
    )

    return manager


def create_engine(
    pipeline,
    strategy="hybrid",
    days=3,
    available_water_l=100.0
):
    manager = create_manager(available_water_l)

    return MultiDaySimulator(
        scenario_manager=manager,
        simulation_days=days,
        water_supply_mode="daily",
        irrigation_strategy=strategy,
        hybrid_pipeline=(
            pipeline if strategy == "hybrid" else None
        )
    )


# ==========================================
# GA TELEMETRY TESTS
# ==========================================

def test_ga_optimization_available(pipeline):

    manager = create_manager()

    result = pipeline.run(
        manager.get_crop_zones(),
        10.0
    )

    assert result.ga_optimization is not None


def test_ga_allocation_consistency(pipeline):

    manager = create_manager()

    result = pipeline.run(
        manager.get_crop_zones(),
        10.0
    )

    telemetry = result.ga_optimization

    assert telemetry.allocations == result.allocations

    assert telemetry.total_allocated_l == pytest.approx(
        result.total_allocated_water_l
    )

    assert telemetry.total_recommended_l == pytest.approx(
        result.total_recommended_water_l
    )

    assert telemetry.available_water_l == pytest.approx(
        result.available_water_l
    )


def test_ga_fitness_history(pipeline):

    manager = create_manager()

    result = pipeline.run(
        manager.get_crop_zones(),
        10.0
    )

    telemetry = result.ga_optimization

    assert len(telemetry.best_fitness_history) > 0

    assert len(telemetry.mean_fitness_history) > 0

    assert all(
        isfinite(value)
        for value in telemetry.best_fitness_history
    )

    assert all(
        isfinite(value)
        for value in telemetry.mean_fitness_history
    )


def test_ga_fitness_metrics(pipeline):

    manager = create_manager()

    result = pipeline.run(
        manager.get_crop_zones(),
        10.0
    )

    telemetry = result.ga_optimization

    assert isfinite(telemetry.best_fitness)

    assert 0 <= telemetry.satisfaction_score <= 1.000001

    assert 0 <= telemetry.utilization_score <= 1.000001


def test_ga_execution_time(pipeline):

    manager = create_manager()

    result = pipeline.run(
        manager.get_crop_zones(),
        10.0
    )

    telemetry = result.ga_optimization

    assert isfinite(telemetry.execution_time_s)

    assert telemetry.execution_time_s >= 0


def test_ga_generation_information(pipeline):

    manager = create_manager()

    result = pipeline.run(
        manager.get_crop_zones(),
        10.0
    )

    telemetry = result.ga_optimization

    assert telemetry.generations_run >= 1

    assert (
        0 <= telemetry.convergence_generation
        <= telemetry.generations_run
    )


def test_ga_constraints_satisfied(pipeline):

    manager = create_manager()

    result = pipeline.run(
        manager.get_crop_zones(),
        10.0
    )

    assert result.ga_optimization.constraints_satisfied

    assert result.total_allocated_water_l <= 10.0 + 1e-6


def test_ga_zero_water_telemetry(pipeline):

    manager = create_manager()

    result = pipeline.run(
        manager.get_crop_zones(),
        0.0
    )

    assert result.ga_optimization is not None

    assert result.total_allocated_water_l == pytest.approx(0.0)

    assert result.ga_optimization.constraints_satisfied


# ==========================================
# MULTI-DAY TELEMETRY TESTS
# ==========================================

def test_daily_ga_telemetry(pipeline):

    engine = create_engine(pipeline)

    result = engine.simulate_day()

    assert result.ga_optimization is not None

    assert result.ga_optimization.constraints_satisfied


def test_multi_day_ga_telemetry(pipeline):

    engine = create_engine(pipeline, days=3)

    history = engine.run(
        rainfall_schedule=[0.0, 5.0, 0.0]
    )

    assert len(history) == 3

    for result in history:

        assert result.ga_optimization is not None

        assert result.ga_optimization.constraints_satisfied

        assert (
            result.ga_optimization.total_allocated_l
            == pytest.approx(result.allocated_water_l)
        )


def test_conventional_has_no_ga_telemetry(pipeline):

    engine = create_engine(
        pipeline,
        strategy="conventional"
    )

    result = engine.simulate_day()

    assert result.ga_optimization is None


# ==========================================
# WATER BALANCE TELEMETRY TESTS
# ==========================================

@pytest.mark.parametrize(
    "strategy",
    ["conventional", "hybrid"]
)
def test_water_balance_metrics(pipeline, strategy):

    engine = create_engine(
        pipeline,
        strategy=strategy
    )

    result = engine.simulate_day(
        rainfall_mm=5.0
    )

    for plot in result.plot_results:

        metrics = [
            plot.unmet_evapotranspiration_mm,
            plot.irrigation_loss_mm,
            plot.rainfall_loss_mm,
            plot.drainage_mm
        ]

        for value in metrics:

            assert isfinite(value)

            assert value >= 0


@pytest.mark.parametrize(
    "strategy",
    ["conventional", "hybrid"]
)
def test_irrigation_loss_consistency(pipeline, strategy):

    engine = create_engine(
        pipeline,
        strategy=strategy
    )

    result = engine.simulate_day()

    for plot in result.plot_results:

        applied_irrigation_mm = (
            plot.allocated_water_l / plot.plot_area_m2
        )

        accounted_irrigation_mm = (
            plot.effective_irrigation_mm
            + plot.irrigation_loss_mm
        )

        assert accounted_irrigation_mm == pytest.approx(
            applied_irrigation_mm
        )


@pytest.mark.parametrize(
    "strategy",
    ["conventional", "hybrid"]
)
def test_rainfall_loss_consistency(pipeline, strategy):

    engine = create_engine(
        pipeline,
        strategy=strategy
    )

    result = engine.simulate_day(
        rainfall_mm=10.0
    )

    for plot in result.plot_results:

        accounted_rainfall_mm = (
            plot.effective_rainfall_mm
            + plot.rainfall_loss_mm
        )

        assert accounted_rainfall_mm == pytest.approx(
            plot.rainfall_mm
        )


def test_unmet_evapotranspiration(pipeline):

    engine = create_engine(
        pipeline,
        strategy="hybrid",
        available_water_l=0.0
    )

    # Simulate completely dry soil.
    for plot in engine.manager.get_crop_zones():
        plot.soil_moisture_pct = 0.0

    result = engine.simulate_day(
        rainfall_mm=0.0,
        evapotranspiration_mm=4.0
    )

    for plot in result.plot_results:

        assert plot.allocated_water_l == pytest.approx(0.0)

        assert plot.evapotranspiration_mm == pytest.approx(0.0)

        assert (
            plot.unmet_evapotranspiration_mm
            == pytest.approx(4.0)
        )

        assert plot.soil_moisture_after_pct == pytest.approx(0.0)


def test_evapotranspiration_conservation(pipeline):

    engine = create_engine(pipeline)

    result = engine.simulate_day(
        rainfall_mm=0.0,
        evapotranspiration_mm=4.0
    )

    for plot in result.plot_results:

        total_et = (
            plot.evapotranspiration_mm
            + plot.unmet_evapotranspiration_mm
        )

        assert total_et == pytest.approx(4.0)