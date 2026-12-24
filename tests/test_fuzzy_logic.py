"""Unit tests for the Fuzzy Logic irrigation decision-making module."""

import pytest

from modules.contracts import CropPlot, IrrigationDecision, WaterPrediction
from modules.fuzzy_logic import (
    FuzzyIrrigationController,
    classify_priority,
    evaluate_all_plots,
    evaluate_irrigation_decision,
)


def _make_plot(
    plot_id: str = "P1",
    crop_type: str = "Tomato",
    plot_area_m2: float = 20.0,
    soil_moisture_pct: float = 30.0,
) -> CropPlot:
    return CropPlot(
        plot_id=plot_id,
        crop_type=crop_type,
        plot_area_m2=plot_area_m2,
        soil_moisture_pct=soil_moisture_pct,
        rainfall_mm=0.0,
        temperature_c=30.0,
        humidity_pct=70.0,
    )


@pytest.fixture(scope="module")
def controller() -> FuzzyIrrigationController:
    return FuzzyIrrigationController()


def test_default_backyard_baseline(controller: FuzzyIrrigationController) -> None:
    plot = _make_plot(plot_area_m2=20.0, soil_moisture_pct=30.0)
    prediction = WaterPrediction(plot_id="P1", predicted_water_l=100.0)

    decision = controller.evaluate(plot, prediction)

    assert isinstance(decision, IrrigationDecision)
    assert decision.plot_id == "P1"
    assert decision.priority_score == pytest.approx(50.0, abs=0.5)
    assert decision.priority_level == "Medium"
    assert decision.recommended_water_l == pytest.approx(55.0, abs=0.5)


@pytest.mark.parametrize(
    "soil_pct, demand_mm, expected_priority, expected_level, expected_factor",
    [
        # Pure single-rule corner cases (R1 to R9)
        (10.0, 10.0, 83.75, "High", 0.93),     # R1: dry + high
        (10.0, 5.0, 83.75, "High", 0.777),     # R2: dry + medium
        (10.0, 1.0, 50.0, "Medium", 0.55),     # R3: dry + low
        (28.0, 10.0, 83.75, "High", 0.777),    # R4: moderate + high
        (28.0, 5.0, 50.0, "Medium", 0.55),     # R5: moderate + medium
        (28.0, 1.0, 16.25, "Low", 0.30),       # R6: moderate + low
        (40.0, 10.0, 16.25, "Low", 0.30),      # R7: wet + high
        (40.0, 5.0, 16.25, "Low", 0.07),       # R8: wet + medium
        (40.0, 1.0, 16.25, "Low", 0.07),       # R9: wet + low
    ],
)
def test_all_nine_rules(
    controller: FuzzyIrrigationController,
    soil_pct: float,
    demand_mm: float,
    expected_priority: float,
    expected_level: str,
    expected_factor: float,
) -> None:
    area_m2 = 10.0
    predicted_l = demand_mm * area_m2
    decision = controller.evaluate(
        _make_plot(plot_area_m2=area_m2, soil_moisture_pct=soil_pct),
        WaterPrediction(plot_id="P1", predicted_water_l=predicted_l),
    )

    assert decision.priority_score == pytest.approx(expected_priority, abs=0.5)
    assert decision.priority_level == expected_level
    assert decision.recommended_water_l / predicted_l == pytest.approx(
        expected_factor, abs=0.01
    )


def test_field_capacity_and_saturated_soil(controller: FuzzyIrrigationController) -> None:
    results = [
        controller.evaluate(
            _make_plot(plot_area_m2=10.0, soil_moisture_pct=moisture),
            WaterPrediction(plot_id="P1", predicted_water_l=50.0),
        )
        for moisture in (40.0, 60.0, 100.0)
    ]

    for decision in results:
        assert decision.priority_level == "Low"
        assert decision.priority_score == pytest.approx(results[0].priority_score)
        assert decision.recommended_water_l == pytest.approx(results[0].recommended_water_l)


def test_demand_above_universe_is_clamped_for_inference(
    controller: FuzzyIrrigationController,
) -> None:
    area_m2 = 10.0
    d15 = controller.evaluate_with_details(
        _make_plot(plot_area_m2=area_m2, soil_moisture_pct=10.0),
        WaterPrediction(plot_id="P1", predicted_water_l=150.0),
    )
    d25 = controller.evaluate_with_details(
        _make_plot(plot_area_m2=area_m2, soil_moisture_pct=10.0),
        WaterPrediction(plot_id="P1", predicted_water_l=250.0),
    )

    assert d25["clamped_demand_mm"] == pytest.approx(15.0)
    assert d25["water_factor"] == pytest.approx(d15["water_factor"])
    assert d25["decision"].priority_score == pytest.approx(d15["decision"].priority_score)
    assert d25["decision"].recommended_water_l <= 250.0


def test_zero_predicted_water_returns_zero_recommendation(
    controller: FuzzyIrrigationController,
) -> None:
    decision = controller.evaluate(
        _make_plot(plot_area_m2=20.0, soil_moisture_pct=10.0),
        WaterPrediction(plot_id="P1", predicted_water_l=0.0),
    )

    assert decision.recommended_water_l == 0.0
    assert 0.0 <= decision.priority_score <= 100.0


def test_area_scalability_across_scenarios(controller: FuzzyIrrigationController) -> None:
    demand_mm = 5.0
    backyard = controller.evaluate(
        _make_plot(plot_id="B", plot_area_m2=20.0, soil_moisture_pct=30.0),
        WaterPrediction(plot_id="B", predicted_water_l=20.0 * demand_mm),
    )
    medium = controller.evaluate(
        _make_plot(plot_id="M", plot_area_m2=500.0, soil_moisture_pct=30.0),
        WaterPrediction(plot_id="M", predicted_water_l=500.0 * demand_mm),
    )
    large = controller.evaluate(
        _make_plot(plot_id="L", plot_area_m2=10000.0, soil_moisture_pct=30.0),
        WaterPrediction(plot_id="L", predicted_water_l=10000.0 * demand_mm),
    )

    assert medium.priority_score == pytest.approx(backyard.priority_score)
    assert large.priority_score == pytest.approx(backyard.priority_score)
    assert medium.recommended_water_l == pytest.approx(backyard.recommended_water_l * 25.0)
    assert large.recommended_water_l == pytest.approx(backyard.recommended_water_l * 500.0)


def test_monotonicity_with_soil_moisture(controller: FuzzyIrrigationController) -> None:
    soil_levels = [0.0, 10.0, 18.0, 25.0, 30.0, 35.0, 40.0, 80.0]
    decisions = [
        controller.evaluate(
            _make_plot(plot_area_m2=10.0, soil_moisture_pct=s),
            WaterPrediction(plot_id="P1", predicted_water_l=60.0),
        )
        for s in soil_levels
    ]

    for earlier, later in zip(decisions, decisions[1:]):
        assert later.priority_score <= earlier.priority_score + 1e-6
        assert later.recommended_water_l <= earlier.recommended_water_l + 1e-6


def test_monotonicity_with_demand(controller: FuzzyIrrigationController) -> None:
    demand_levels = [0.5, 2.0, 3.5, 5.0, 7.0, 9.0, 12.0]
    decisions = [
        controller.evaluate(
            _make_plot(plot_area_m2=10.0, soil_moisture_pct=25.0),
            WaterPrediction(plot_id="P1", predicted_water_l=10.0 * d),
        )
        for d in demand_levels
    ]

    for earlier, later in zip(decisions, decisions[1:]):
        assert later.priority_score >= earlier.priority_score - 1e-6
        assert later.recommended_water_l >= earlier.recommended_water_l - 1e-6


def test_evaluate_all_plots_matches_by_id_and_preserves_order() -> None:
    plots = [
        _make_plot(plot_id="Z1", crop_type="Rice", plot_area_m2=20.0, soil_moisture_pct=15.0),
        _make_plot(plot_id="Z2", crop_type="Corn", plot_area_m2=20.0, soil_moisture_pct=30.0),
        _make_plot(plot_id="Z3", crop_type="Chilli", plot_area_m2=20.0, soil_moisture_pct=42.0),
    ]
    # Deliberately reversed order
    predictions = [
        WaterPrediction(plot_id="Z3", predicted_water_l=40.0),
        WaterPrediction(plot_id="Z1", predicted_water_l=160.0),
        WaterPrediction(plot_id="Z2", predicted_water_l=100.0),
    ]

    decisions = evaluate_all_plots(plots, predictions)

    assert [d.plot_id for d in decisions] == ["Z1", "Z2", "Z3"]
    assert decisions[0].priority_level == "High"
    assert decisions[1].priority_level == "Medium"
    assert decisions[2].priority_level == "Low"


def test_evaluate_with_details_contains_memberships(
    controller: FuzzyIrrigationController,
) -> None:
    details = controller.evaluate_with_details(
        _make_plot(plot_area_m2=20.0, soil_moisture_pct=30.0),
        WaterPrediction(plot_id="P1", predicted_water_l=100.0),
    )

    assert details["demand_mm"] == pytest.approx(5.0)
    assert details["soil_memberships"]["moderate"] == pytest.approx(0.8)
    assert details["demand_memberships"]["medium"] == pytest.approx(1.0)
    assert 0.0 <= details["water_factor"] <= 1.0


def test_module_level_wrapper_matches_controller(
    controller: FuzzyIrrigationController,
) -> None:
    plot = _make_plot(plot_area_m2=25.0, soil_moisture_pct=22.0)
    prediction = WaterPrediction(plot_id="P1", predicted_water_l=175.0)

    assert evaluate_irrigation_decision(plot, prediction) == controller.evaluate(
        plot, prediction
    )


@pytest.mark.parametrize(
    "score, expected",
    [
        (0.0, "Low"),
        (39.99, "Low"),
        (40.0, "Medium"),
        (69.99, "Medium"),
        (70.0, "High"),
        (100.0, "High"),
    ],
)
def test_classify_priority_boundaries(score: float, expected: str) -> None:
    assert classify_priority(score) == expected


def test_validation_errors(controller: FuzzyIrrigationController) -> None:
    valid_plot = _make_plot()
    valid_pred = WaterPrediction(plot_id="P1", predicted_water_l=50.0)

    with pytest.raises(TypeError):
        controller.evaluate("not-a-plot", valid_pred)  # type: ignore[arg-type]

    with pytest.raises(TypeError):
        controller.evaluate(valid_plot, "not-a-prediction")  # type: ignore[arg-type]

    with pytest.raises(ValueError, match="Mismatched plot_id"):
        controller.evaluate(valid_plot, WaterPrediction(plot_id="P2", predicted_water_l=50.0))

    with pytest.raises(ValueError, match="Unsupported crop type"):
        controller.evaluate(_make_plot(crop_type="Durian"), valid_pred)

    with pytest.raises(ValueError, match="plot_area_m2"):
        controller.evaluate(_make_plot(plot_area_m2=0.0), valid_pred)

    with pytest.raises(ValueError, match="soil_moisture_pct"):
        controller.evaluate(_make_plot(soil_moisture_pct=105.0), valid_pred)

    with pytest.raises(ValueError, match="predicted_water_l"):
        controller.evaluate(valid_plot, WaterPrediction(plot_id="P1", predicted_water_l=-1.0))

    with pytest.raises(ValueError, match="finite"):
        controller.evaluate(
            valid_plot, WaterPrediction(plot_id="P1", predicted_water_l=float("nan"))
        )

    with pytest.raises(ValueError, match="finite"):
        controller.evaluate(_make_plot(soil_moisture_pct=True), valid_pred)  # type: ignore[arg-type]

    with pytest.raises(ValueError, match="same length"):
        evaluate_all_plots([valid_plot], [])

    with pytest.raises(ValueError, match="Duplicate plot_id"):
        evaluate_all_plots([valid_plot, valid_plot], [valid_pred, valid_pred])

    with pytest.raises(ValueError, match="Missing water prediction"):
        evaluate_all_plots([valid_plot], [WaterPrediction(plot_id="P9", predicted_water_l=50.0)])