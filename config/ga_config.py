"""
Genetic Algorithm configuration for water allocation optimisation (Module 5).

Defines chromosome bounds, fitness function weights, constraint penalty
coefficients, and default PyGAD / evolutionary operator hyperparameters.
"""

from config.settings import RANDOM_SEED

# Priority weighting parameters
# Maps fuzzy priority score p in [0, 100] to weight:
#   w_i = MIN_PRIORITY_WEIGHT + (1 - MIN_PRIORITY_WEIGHT) * (p_i / 100) ** PRIORITY_EXPONENT
MIN_PRIORITY_WEIGHT = 0.10
PRIORITY_EXPONENT = 1.5

# Fitness objective balance: J(x) = SATISFACTION_WEIGHT * S(x) + UTILIZATION_WEIGHT * U(x)
SATISFACTION_WEIGHT = 0.85
UTILIZATION_WEIGHT = 0.15

# Constraint penalty coefficients for infeasible chromosomes
INFEASIBILITY_BASE_PENALTY = 1.0
BUDGET_PENALTY_WEIGHT = 10.0
BOUND_PENALTY_WEIGHT = 10.0
CONSTRAINT_TOLERANCE_L = 1e-6

# Default Genetic Algorithm hyperparameters
DEFAULT_NUM_GENERATIONS = 80
DEFAULT_POPULATION_SIZE = 40
DEFAULT_NUM_PARENTS_MATING = 20
DEFAULT_KEEP_ELITISM = 2
DEFAULT_TOURNAMENT_K = 3
DEFAULT_CROSSOVER_PROBABILITY = 0.85
DEFAULT_MUTATION_PROBABILITY = 0.25
DEFAULT_MUTATION_SIGMA_RATIO = 0.18
DEFAULT_RANDOM_SEED = RANDOM_SEED

# Stop criteria / convergence evaluation thresholds
DEFAULT_STOP_CRITERIA = "saturate_25"
CONVERGENCE_TARGET_RATIO = 0.99

# Supported priority levels from Module 4 contract
VALID_PRIORITY_LEVELS = ("Low", "Medium", "High")
