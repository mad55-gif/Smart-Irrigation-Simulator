import pytest

from modules.scenario_manager import ScenarioManager


def test_backyard_scenario():

    manager = ScenarioManager("backyard")

    assert manager.total_area_m2 == 20
    assert manager.available_water_l == 100


def test_medium_scenario():

    manager = ScenarioManager("medium")

    assert manager.total_area_m2 == 500
    assert manager.available_water_l == 2000


def test_large_scenario():

    manager = ScenarioManager("large")

    assert manager.total_area_m2 == 10000
    assert manager.available_water_l == 40000


def test_invalid_scenario():

    with pytest.raises(ValueError):
        ScenarioManager("unknown")


def test_custom_land_area():

    manager = ScenarioManager(
        "backyard",
        total_area_m2=50
    )

    assert manager.total_area_m2 == 50


def test_custom_water_supply():

    manager = ScenarioManager(
        "medium",
        available_water_l=3000
    )

    assert manager.available_water_l == 3000


def test_invalid_land_area():

    with pytest.raises(ValueError):

        ScenarioManager(
            "backyard",
            total_area_m2=0
        )


def test_negative_water_supply():

    with pytest.raises(ValueError):

        ScenarioManager(
            "backyard",
            available_water_l=-100
        )


def test_add_crop_zone():

    manager = ScenarioManager("backyard")

    manager.add_crop_zone(
        "P001",
        "Corn",
        5
    )

    assert len(manager.get_crop_zones()) == 1
    assert manager.get_used_area() == 5


def test_exceed_land_area():

    manager = ScenarioManager("backyard")

    with pytest.raises(ValueError):

        manager.add_crop_zone(
            "P001",
            "Corn",
            25
        )


def test_combined_zones_exceed_area():

    manager = ScenarioManager("backyard")

    manager.add_crop_zone("P001", "Corn", 15)

    with pytest.raises(ValueError):

        manager.add_crop_zone(
            "P002",
            "Tomato",
            10
        )

    assert len(manager.get_crop_zones()) == 1


def test_remaining_land_area():

    manager = ScenarioManager("backyard")

    manager.add_crop_zone(
        "P001",
        "Corn",
        8
    )

    assert manager.get_remaining_area() == 12


def test_remove_crop_zone():

    manager = ScenarioManager("backyard")

    manager.add_crop_zone("P001", "Corn", 10)

    manager.remove_crop_zone("P001")

    assert manager.get_remaining_area() == 20


def test_create_equal_zones():

    manager = ScenarioManager("backyard")

    manager.create_equal_zones([
        "Rice",
        "Corn",
        "Tomato",
        "Chilli"
    ])

    assert len(manager.get_crop_zones()) == 4

    for plot in manager.get_crop_zones():

        assert plot.plot_area_m2 == 5

    assert manager.get_remaining_area() == pytest.approx(0)


def test_water_requirement_estimation():

    manager = ScenarioManager("medium")

    manager.create_equal_zones([
        "Corn",
        "Tomato"
    ])

    result = manager.estimate_water_requirement(5)

    assert result == 2500


def test_scenario_summary():

    manager = ScenarioManager("large")

    manager.create_equal_zones([
        "Corn",
        "Tomato"
    ])

    summary = manager.get_scenario_summary()

    assert summary["number_of_zones"] == 2

    assert summary["land_utilisation_pct"] == 100

    assert summary["cultivated_area_m2"] == 10000


def test_invalid_crop_does_not_create_zones():

    manager = ScenarioManager("backyard")

    with pytest.raises(ValueError):

        manager.create_equal_zones([
            "Corn",
            "Invalid Crop"
        ])

    assert len(manager.get_crop_zones()) == 0


def test_partial_land_water_requirement():

    manager = ScenarioManager("backyard")

    manager.add_crop_zone("P001", "Corn", 5)

    assert manager.estimate_water_requirement(5) == 25


def test_zero_water_supply():

    manager = ScenarioManager(
        "backyard",
        available_water_l=0
    )

    assert manager.available_water_l == 0


def test_negative_irrigation_depth():

    manager = ScenarioManager("backyard")

    with pytest.raises(ValueError):

        manager.estimate_water_requirement(-5)