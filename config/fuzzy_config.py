"""
Fuzzy logic configuration for irrigation decision-making (Module 4).

Membership functions are anchored to the repository's prototype soil water
balance parameters in config/settings.py (notably field capacity = 40%
volumetric soil moisture and sample daily demand = 5 mm/day).
"""

from config.settings import (
    DEFAULT_FIELD_CAPACITY_PCT,
    MAX_PERCENTAGE,
    MIN_PERCENTAGE,
)

# Priority classification thresholds (0 to 100 scale)
PRIORITY_MIN_SCORE = 0.0
PRIORITY_MAX_SCORE = 100.0
PRIORITY_LOW_MAX = 40.0
PRIORITY_MEDIUM_MAX = 70.0

PRIORITY_LEVEL_LOW = "Low"
PRIORITY_LEVEL_MEDIUM = "Medium"
PRIORITY_LEVEL_HIGH = "High"

# Universe bounds and step sizes: (start, stop, step)
# Soil moisture spans 0-100% so saturated/flooded inputs never crash inference,
# while the "wet" membership reaches 1.0 at DEFAULT_FIELD_CAPACITY_PCT (40%).
SOIL_MOISTURE_RANGE = (MIN_PERCENTAGE, MAX_PERCENTAGE, 0.5)
DEMAND_MM_RANGE = (0.0, 15.0, 0.1)
PRIORITY_SCORE_RANGE = (PRIORITY_MIN_SCORE, PRIORITY_MAX_SCORE, 0.5)
WATER_FACTOR_RANGE = (0.0, 1.0, 0.005)

# Defuzzification method used by scikit-fuzzy consequents
DEFUZZIFICATION_METHOD = "centroid"

# Input membership functions: term -> (shape, parameters)
SOIL_MOISTURE_MFS = {
    "dry": ("trapmf", (0.0, 0.0, 12.0, 24.0)),
    "moderate": ("trimf", (16.0, 28.0, 38.0)),
    "wet": ("trapmf", (32.0, DEFAULT_FIELD_CAPACITY_PCT, 100.0, 100.0)),
}

DEMAND_MM_MFS = {
    "low": ("trapmf", (0.0, 0.0, 2.0, 4.5)),
    "medium": ("trimf", (2.5, 5.0, 8.0)),
    "high": ("trapmf", (6.0, 9.0, 15.0, 15.0)),
}

# Output membership functions: term -> (shape, parameters)
PRIORITY_SCORE_MFS = {
    "low": ("trapmf", (0.0, 0.0, 15.0, 45.0)),
    "medium": ("trimf", (25.0, 50.0, 75.0)),
    "high": ("trapmf", (55.0, 85.0, 100.0, 100.0)),
}

WATER_FACTOR_MFS = {
    "minimal": ("trapmf", (0.0, 0.0, 0.05, 0.20)),
    "low": ("trimf", (0.10, 0.30, 0.50)),
    "medium": ("trimf", (0.35, 0.55, 0.75)),
    "high": ("trimf", (0.60, 0.78, 0.95)),
    "full": ("trapmf", (0.80, 0.95, 1.0, 1.0)),
}

# 9-rule Mamdani IF-THEN rule base:
# (rule_id, soil_moisture_term, demand_term, priority_term, water_factor_term)
FUZZY_RULES = (
    ("R1", "dry", "high", "high", "full"),
    ("R2", "dry", "medium", "high", "high"),
    ("R3", "dry", "low", "medium", "medium"),
    ("R4", "moderate", "high", "high", "high"),
    ("R5", "moderate", "medium", "medium", "medium"),
    ("R6", "moderate", "low", "low", "low"),
    ("R7", "wet", "high", "low", "low"),
    ("R8", "wet", "medium", "low", "minimal"),
    ("R9", "wet", "low", "low", "minimal"),
)