"""
Global configuration for the Smart Irrigation Simulator.
"""

PROJECT_NAME = (
    "Smart Irrigation and Crop Water Management System Simulator"
)

PROJECT_VERSION = "0.1.0"

GROUP_NAME = "S3G1 Group 6"

# Supported crop types
SUPPORTED_CROPS = (
    "Rice",
    "Corn",
    "Tomato",
    "Chilli"
)

# Default simulation inputs
DEFAULT_PLOT_AREA_M2 = 10.0
DEFAULT_SOIL_MOISTURE_PCT = 30.0
DEFAULT_TEMPERATURE_C = 30.0
DEFAULT_HUMIDITY_PCT = 70.0
DEFAULT_RAINFALL_MM = 0.0
DEFAULT_AVAILABLE_WATER_L = 100.0

# Simulation duration
SIMULATION_STEP_DAYS = 1

# Percentage validation
MIN_PERCENTAGE = 0.0
MAX_PERCENTAGE = 100.0

# Reproducibility
RANDOM_SEED = 42