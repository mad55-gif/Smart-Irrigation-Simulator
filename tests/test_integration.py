
"""
End-to-end integration tests for the hybrid AI pipeline.
"""

import pytest

from modules.contracts import CropPlot

from modules.hybrid_pipeline import (
    HybridIrrigationPipeline
)


@pytest.fixture(scope="module")
def pipeline():

    return HybridIrrigationPipeline()


@pytest.fixture
def sample_plots():

    return [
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


def test_complete_hybrid_pipeline(
    pipeline,
    sample_plots
):

    result = pipeline.run(sample_plots, 50.0)

    assert len(result.predictions) == 4
    assert len(result.decisions) == 4
    assert len(result.allocations) == 4


def test_water_supply_constraint(
    pipeline,
    sample_plots
):

    result = pipeline.run(sample_plots, 10.0)

    assert result.total_allocated_water_l <= 10.0 + 1e-6
    assert result.remaining_water_l >= 0


def test_zero_water_supply(
    pipeline,
    sample_plots
):

    result = pipeline.run(sample_plots, 0.0)

    assert result.total_allocated_water_l == pytest.approx(0.0)

    for allocation in result.allocations:
        assert allocation.allocated_water_l == pytest.approx(0.0)


def test_abundant_water_supply(
    pipeline,
    sample_plots
):

    result = pipeline.run(sample_plots, 100000.0)

    assert result.total_allocated_water_l == pytest.approx(
        result.total_recommended_water_l,
        abs=1e-6
    )


def test_non_negative_outputs(
    pipeline,
    sample_plots
):

    result = pipeline.run(sample_plots, 50.0)

    for prediction in result.predictions:
        assert prediction.predicted_water_l >= 0

    for decision in result.decisions:
        assert decision.recommended_water_l >= 0
        assert 0 <= decision.priority_score <= 100

    for allocation in result.allocations:
        assert allocation.allocated_water_l >= 0


def test_individual_allocation_limits(
    pipeline,
    sample_plots
):

    result = pipeline.run(sample_plots, 50.0)

    recommendations = {
        item.plot_id: item.recommended_water_l
        for item in result.decisions
    }

    for allocation in result.allocations:

        assert allocation.allocated_water_l <= (
            recommendations[allocation.plot_id] + 1e-6
        )


def test_plot_id_consistency(
    pipeline,
    sample_plots
):

    result = pipeline.run(sample_plots, 50.0)

    expected = {
        plot.plot_id for plot in sample_plots
    }

    assert {
        item.plot_id for item in result.predictions
    } == expected

    assert {
        item.plot_id for item in result.decisions
    } == expected

    assert {
        item.plot_id for item in result.allocations
    } == expected


def test_water_budget_conservation(
    pipeline,
    sample_plots
):

    result = pipeline.run(sample_plots, 50.0)

    assert (
        result.total_allocated_water_l
        + result.remaining_water_l
    ) == pytest.approx(50.0)


def test_demand_coverage(
    pipeline,
    sample_plots
):

    result = pipeline.run(sample_plots, 50.0)

    assert 0 <= result.demand_coverage_pct <= 100.000001


def test_empty_plots(pipeline):

    with pytest.raises(ValueError):
        pipeline.run([], 50.0)


@pytest.mark.parametrize(
    "invalid_supply",
    [-1.0, float("nan"), float("inf")]
)
def test_invalid_water_supply(
    pipeline,
    sample_plots,
    invalid_supply
):

    with pytest.raises(ValueError):
        pipeline.run(sample_plots, invalid_supply)


def test_duplicate_plot_ids(
    pipeline,
    sample_plots
):

    duplicated_plots = [
        sample_plots[0],
        sample_plots[0]
    ]

    with pytest.raises(ValueError):
        pipeline.run(duplicated_plots, 50.0)