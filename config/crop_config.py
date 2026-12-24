"""
Crop information supported by the simulator.
"""

CROP_CONFIG = {
    "Rice": {
        "local_name": "Padi",
        "scientific_name": "Oryza sativa",
        "category": "Cereal"
    },
    "Corn": {
        "local_name": "Jagung",
        "scientific_name": "Zea mays",
        "category": "Cereal"
    },
    "Tomato": {
        "local_name": "Tomato",
        "scientific_name": "Solanum lycopersicum",
        "category": "Vegetable"
    },
    "Chilli": {
        "local_name": "Cili",
        "scientific_name": "Capsicum spp.",
        "category": "Vegetable"
    }
}


def get_supported_crops():
    return list(CROP_CONFIG.keys())


def get_crop_information(crop_type):

    if crop_type not in CROP_CONFIG:
        raise ValueError(
            f"Unsupported crop type: {crop_type}"
        )

    return CROP_CONFIG[crop_type].copy()