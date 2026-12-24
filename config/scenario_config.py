"""
Farming scenario configuration.

All default land sizes and water supplies are
prototype assumptions for simulation purposes.
"""

SCENARIO_CONFIG = {
    "backyard": {
        "name": "Backyard Garden",
        "description": "Small land behind a residential house.",
        "default_area_m2": 20.0,
        "default_water_l": 100.0,
        "default_zones": 4
    },

    "medium": {
        "name": "Medium Farm",
        "description": "Medium-scale agricultural land.",
        "default_area_m2": 500.0,
        "default_water_l": 2000.0,
        "default_zones": 4
    },

    "large": {
        "name": "Large Farm",
        "description": "Large-scale commercial agricultural land.",
        "default_area_m2": 10000.0,
        "default_water_l": 40000.0,
        "default_zones": 4
    }
}


def get_available_scenarios():

    return list(SCENARIO_CONFIG.keys())


def get_scenario_config(scenario_id):

    if scenario_id not in SCENARIO_CONFIG:
        raise ValueError(
            f"Unknown farming scenario: {scenario_id}"
        )

    return SCENARIO_CONFIG[scenario_id].copy()