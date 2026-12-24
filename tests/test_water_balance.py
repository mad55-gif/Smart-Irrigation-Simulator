import pytest

from modules.water_balance import SoilWaterBalance


def test_moisture_to_storage():

    model = SoilWaterBalance()

    assert model.moisture_to_storage(30) == 90


def test_storage_to_moisture():

    model = SoilWaterBalance()

    assert model.storage_to_moisture(90) == 30


def test_backyard_water_balance():

    model = SoilWaterBalance()

    result = model.calculate(
        30, 0, 25, 5
    )

    assert result.irrigation_mm == 5

    assert result.soil_moisture_after_pct == pytest.approx(
        30.1666666667
    )


def test_medium_water_balance():

    model = SoilWaterBalance()

    result = model.calculate(
        30, 0, 500, 125
    )

    assert result.irrigation_mm == 4

    assert result.soil_moisture_after_pct == pytest.approx(
        29.8666666667
    )


def test_large_water_balance():

    model = SoilWaterBalance()

    result = model.calculate(
        30, 0, 10000, 2500
    )

    assert result.irrigation_mm == 4

    assert result.soil_moisture_after_pct == pytest.approx(
        29.8666666667
    )


def test_area_scalability():

    model = SoilWaterBalance()

    small = model.calculate(
        30, 0, 20, 5
    )

    large = model.calculate(
        30, 0, 10000, 2500
    )

    assert small.soil_moisture_after_pct == pytest.approx(
        large.soil_moisture_after_pct
    )


def test_rainfall_increases_moisture():

    model = SoilWaterBalance()

    result = model.calculate(
        20, 10, 0, 10, 0
    )

    assert result.soil_moisture_after_pct > 20


def test_irrigation_increases_moisture():

    model = SoilWaterBalance()

    result = model.calculate(
        20, 0, 50, 10, 0
    )

    assert result.soil_moisture_after_pct > 20


def test_evapotranspiration_reduces_moisture():

    model = SoilWaterBalance()

    result = model.calculate(
        30, 0, 0, 10, 5
    )

    assert result.soil_moisture_after_pct < 30


def test_excess_water_drains():

    model = SoilWaterBalance()

    result = model.calculate(
        39, 50, 100, 10, 0
    )

    assert result.drainage_mm > 0

    assert result.soil_moisture_after_pct == pytest.approx(
        40
    )


def test_zero_moisture_limit():

    model = SoilWaterBalance()

    result = model.calculate(
        1, 0, 0, 10, 20
    )

    assert result.soil_moisture_after_pct == 0

    assert result.unmet_evapotranspiration_mm > 0


def test_invalid_plot_area():

    model = SoilWaterBalance()

    with pytest.raises(ValueError):
        model.calculate(30, 0, 50, 0)


def test_negative_irrigation():

    model = SoilWaterBalance()

    with pytest.raises(ValueError):
        model.calculate(30, 0, -50, 10)


def test_negative_rainfall():

    model = SoilWaterBalance()

    with pytest.raises(ValueError):
        model.calculate(30, -5, 50, 10)


def test_invalid_soil_moisture():

    model = SoilWaterBalance()

    with pytest.raises(ValueError):
        model.calculate(120, 0, 50, 10)


def test_invalid_root_depth():

    with pytest.raises(ValueError):
        SoilWaterBalance(root_depth_mm=0)


def test_invalid_irrigation_efficiency():

    with pytest.raises(ValueError):
        SoilWaterBalance(irrigation_efficiency=1.5)


def test_irrigation_loss():

    model = SoilWaterBalance()

    result = model.calculate(
        30, 0, 100, 10
    )

    assert result.irrigation_mm == 10

    assert result.effective_irrigation_mm == pytest.approx(
        9
    )

    assert result.irrigation_loss_mm == pytest.approx(
        1
    )


def test_rainfall_loss():

    model = SoilWaterBalance()

    result = model.calculate(
        30, 10, 0, 10
    )

    assert result.effective_rainfall_mm == pytest.approx(
        8
    )

    assert result.rainfall_loss_mm == pytest.approx(
        2
    )


def test_complete_water_mass_balance():

    model = SoilWaterBalance()

    result = model.calculate(
        35, 30, 100, 10, 4
    )

    total_input = (
        result.initial_storage_mm
        + result.rainfall_mm
        + result.irrigation_mm
    )

    total_output = (
        result.final_storage_mm
        + result.rainfall_loss_mm
        + result.irrigation_loss_mm
        + result.evapotranspiration_mm
        + result.drainage_mm
    )

    assert total_input == pytest.approx(
        total_output
    )