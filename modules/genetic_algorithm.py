"""
Genetic Algorithm water allocation optimisation module (Module 5).

Optimises daily irrigation water allocation across multiple crop zones using
PyGAD and NumPy, respecting non-negativity, per-zone recommended demand caps,
and total available water supply constraints.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from pathlib import Path
import sys
import time
from typing import Any, Optional, Sequence

if __name__ == "__main__" and __package__ is None:
    _project_root = str(Path(__file__).resolve().parent.parent)
    if _project_root not in sys.path:
        sys.path.insert(0, _project_root)

import numpy as np
import pygad

from config.ga_config import (
    BOUND_PENALTY_WEIGHT,
    BUDGET_PENALTY_WEIGHT,
    CONSTRAINT_TOLERANCE_L,
    CONVERGENCE_TARGET_RATIO,
    DEFAULT_CROSSOVER_PROBABILITY,
    DEFAULT_KEEP_ELITISM,
    DEFAULT_MUTATION_PROBABILITY,
    DEFAULT_MUTATION_SIGMA_RATIO,
    DEFAULT_NUM_GENERATIONS,
    DEFAULT_NUM_PARENTS_MATING,
    DEFAULT_POPULATION_SIZE,
    DEFAULT_RANDOM_SEED,
    DEFAULT_STOP_CRITERIA,
    DEFAULT_TOURNAMENT_K,
    INFEASIBILITY_BASE_PENALTY,
    MIN_PRIORITY_WEIGHT,
    PRIORITY_EXPONENT,
    SATISFACTION_WEIGHT,
    UTILIZATION_WEIGHT,
    VALID_PRIORITY_LEVELS,
)
from config.fuzzy_config import PRIORITY_MAX_SCORE, PRIORITY_MIN_SCORE
from modules.contracts import IrrigationDecision, WaterAllocation


@dataclass(frozen=True)
class GAConfig:
    """Configuration parameters for the Genetic Algorithm water allocator."""

    num_generations: int = DEFAULT_NUM_GENERATIONS
    sol_per_pop: int = DEFAULT_POPULATION_SIZE
    num_parents_mating: int = DEFAULT_NUM_PARENTS_MATING
    keep_elitism: int = DEFAULT_KEEP_ELITISM
    tournament_k: int = DEFAULT_TOURNAMENT_K
    crossover_probability: float = DEFAULT_CROSSOVER_PROBABILITY
    mutation_probability: float = DEFAULT_MUTATION_PROBABILITY
    mutation_sigma_ratio: float = DEFAULT_MUTATION_SIGMA_RATIO
    random_seed: Optional[int] = DEFAULT_RANDOM_SEED
    stop_criteria: Optional[str] = DEFAULT_STOP_CRITERIA
    parent_selection_type: Any = "custom_tournament"
    crossover_type: Any = "custom_arithmetic"
    mutation_type: Any = "custom_bounded"

    def __post_init__(self) -> None:
        if isinstance(self.num_generations, bool) or not isinstance(self.num_generations, int):
            raise ValueError("num_generations must be an integer.")
        if self.num_generations < 1:
            raise ValueError("num_generations must be at least 1.")

        if isinstance(self.sol_per_pop, bool) or not isinstance(self.sol_per_pop, int):
            raise ValueError("sol_per_pop must be an integer.")
        if self.sol_per_pop < 4:
            raise ValueError("sol_per_pop must be at least 4.")

        if isinstance(self.num_parents_mating, bool) or not isinstance(self.num_parents_mating, int):
            raise ValueError("num_parents_mating must be an integer.")
        if not (2 <= self.num_parents_mating <= self.sol_per_pop):
            raise ValueError("num_parents_mating must be between 2 and sol_per_pop.")

        if isinstance(self.keep_elitism, bool) or not isinstance(self.keep_elitism, int):
            raise ValueError("keep_elitism must be an integer.")
        if not (0 <= self.keep_elitism < self.sol_per_pop):
            raise ValueError("keep_elitism must be between 0 and sol_per_pop - 1.")

        if isinstance(self.tournament_k, bool) or not isinstance(self.tournament_k, int):
            raise ValueError("tournament_k must be an integer.")
        if not (2 <= self.tournament_k <= self.sol_per_pop):
            raise ValueError("tournament_k must be between 2 and sol_per_pop.")

        for name, prob in (
            ("crossover_probability", self.crossover_probability),
            ("mutation_probability", self.mutation_probability),
        ):
            val = _validate_finite_float(prob, name)
            if not (0.0 <= val <= 1.0):
                raise ValueError(f"{name} must be between 0.0 and 1.0.")

        sigma = _validate_finite_float(self.mutation_sigma_ratio, "mutation_sigma_ratio")
        if sigma <= 0.0:
            raise ValueError("mutation_sigma_ratio must be greater than zero.")

        if self.random_seed is not None and (
            isinstance(self.random_seed, bool) or not isinstance(self.random_seed, int)
        ):
            raise ValueError("random_seed must be an integer or None.")


@dataclass(frozen=True)
class OptimizationResult:
    """Detailed output and convergence telemetry from a GA water allocation run."""

    allocations: tuple[WaterAllocation, ...]
    best_fitness: float
    satisfaction_score: float
    utilization_score: float
    total_recommended_l: float
    total_allocated_l: float
    available_water_l: float
    best_fitness_history: tuple[float, ...]
    mean_fitness_history: tuple[float, ...]
    generations_run: int
    convergence_generation: int
    execution_time_s: float
    constraints_satisfied: bool


def _validate_finite_float(value: object, field_name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float, np.floating, np.integer)):
        raise ValueError(f"{field_name} must be a finite number.")
    numeric = float(value)
    if not math.isfinite(numeric):
        raise ValueError(f"{field_name} must be finite.")
    return numeric


def _validate_inputs(
    decisions: Sequence[IrrigationDecision],
    available_water_l: float,
) -> tuple[list[IrrigationDecision], float]:
    """Validate IrrigationDecision sequence and available water supply."""
    if isinstance(decisions, (str, bytes)) or not isinstance(decisions, Sequence):
        raise TypeError("decisions must be a sequence of IrrigationDecision instances.")
    if len(decisions) == 0:
        raise ValueError("At least one IrrigationDecision is required.")

    supply = _validate_finite_float(available_water_l, "available_water_l")
    if supply < 0.0:
        raise ValueError("available_water_l cannot be negative.")

    validated: list[IrrigationDecision] = []
    seen_plot_ids: set[str] = set()

    for item in decisions:
        if not isinstance(item, IrrigationDecision):
            raise TypeError("All items in decisions must be IrrigationDecision instances.")
        if not isinstance(item.plot_id, str) or not item.plot_id.strip():
            raise ValueError("IrrigationDecision.plot_id must be a non-empty string.")
        if item.plot_id in seen_plot_ids:
            raise ValueError(f"Duplicate plot_id in decisions: {item.plot_id}")

        score = _validate_finite_float(item.priority_score, "priority_score")
        if not (PRIORITY_MIN_SCORE <= score <= PRIORITY_MAX_SCORE):
            raise ValueError(
                f"priority_score must be between {PRIORITY_MIN_SCORE} and {PRIORITY_MAX_SCORE}."
            )

        if item.priority_level not in VALID_PRIORITY_LEVELS:
            raise ValueError(
                f"priority_level must be one of {VALID_PRIORITY_LEVELS}."
            )

        rec_water = _validate_finite_float(item.recommended_water_l, "recommended_water_l")
        if rec_water < 0.0:
            raise ValueError("recommended_water_l cannot be negative.")

        seen_plot_ids.add(item.plot_id)
        validated.append(item)

    return validated, supply


def compute_priority_weights(priority_scores: np.ndarray) -> np.ndarray:
    """Convert priority scores in [0, 100] into strictly positive optimisation weights."""
    normalized = np.clip(np.asarray(priority_scores, dtype=float) / PRIORITY_MAX_SCORE, 0.0, 1.0)
    return MIN_PRIORITY_WEIGHT + (1.0 - MIN_PRIORITY_WEIGHT) * np.power(
        normalized, PRIORITY_EXPONENT
    )


def repair_chromosome(
    chromosome: np.ndarray,
    upper_bounds: np.ndarray,
    available_water_l: float,
) -> np.ndarray:
    """
    Project a chromosome onto the feasible region:
      0 <= x_i <= R_i  and  sum(x_i) <= available_water_l.
    """
    repaired = np.clip(np.asarray(chromosome, dtype=float).copy(), 0.0, upper_bounds)

    if available_water_l <= 0.0:
        return np.zeros_like(repaired)

    total = math.fsum(repaired.tolist())
    if total > available_water_l:
        scale = available_water_l / total
        repaired = np.clip(repaired * scale, 0.0, upper_bounds)

    # Guard against IEEE-754 overshoot in both exact fsum and sequential subtraction
    # (e.g. EnvironmentalSimulator.consume_water subtracts allocations one by one).
    while True:
        exact_total = math.fsum(repaired.tolist())
        remaining = available_water_l
        for val in repaired:
            remaining -= float(val)
        if exact_total <= available_water_l and remaining >= 0.0:
            break
        overshoot = max(exact_total - available_water_l, -remaining, math.ulp(available_water_l))
        largest_idx = int(np.argmax(repaired))
        if repaired[largest_idx] <= 0.0:
            break
        repaired[largest_idx] = max(0.0, repaired[largest_idx] - overshoot)

    return repaired


def evaluate_chromosome_metrics(
    chromosome: np.ndarray,
    upper_bounds: np.ndarray,
    priority_weights: np.ndarray,
    available_water_l: float,
) -> dict[str, float | bool]:
    """
    Compute objective components, constraint violations, and scalar fitness.

    Fitness formulation (maximisation):
      S(x) = 1 - sum_i(w_i * R_i * (1 - x_i / R_i)^2) / sum_i(w_i * R_i)
      U(x) = min(1, sum_i(x_i) / min(W_avail, sum_i(R_i)))
      J(x) = alpha * S(x) + (1 - alpha) * U(x)
    Infeasible solutions incur a base infeasibility offset plus normalised penalties
    so every feasible allocation strictly outranks every infeasible allocation.
    """
    genes = np.asarray(chromosome, dtype=float)
    clipped = np.clip(genes, 0.0, upper_bounds)

    lower_violation = float(np.sum(np.maximum(0.0, -genes)))
    upper_violation = float(np.sum(np.maximum(0.0, genes - upper_bounds)))
    bound_violation = lower_violation + upper_violation

    total_allocated_raw = math.fsum(genes.tolist())
    budget_violation = max(0.0, total_allocated_raw - available_water_l)

    active_mask = upper_bounds > 0.0
    total_weighted_demand = float(np.sum(priority_weights[active_mask] * upper_bounds[active_mask]))

    if total_weighted_demand <= 0.0:
        satisfaction_score = 1.0
    else:
        rel_deficit = (upper_bounds[active_mask] - clipped[active_mask]) / upper_bounds[active_mask]
        weighted_sq_deficit = float(
            np.sum(priority_weights[active_mask] * upper_bounds[active_mask] * (rel_deficit ** 2))
        )
        satisfaction_score = max(0.0, min(1.0, 1.0 - weighted_sq_deficit / total_weighted_demand))

    total_recommended = float(np.sum(upper_bounds))
    target_water = min(available_water_l, total_recommended)
    if target_water <= 0.0:
        utilization_score = 1.0 if total_allocated_raw <= CONSTRAINT_TOLERANCE_L else 0.0
    else:
        clipped_sum = math.fsum(clipped.tolist())
        utilization_score = max(0.0, min(1.0, clipped_sum / target_water))

    base_objective = (
        SATISFACTION_WEIGHT * satisfaction_score
        + UTILIZATION_WEIGHT * utilization_score
    )

    is_feasible = (
        bound_violation <= CONSTRAINT_TOLERANCE_L
        and budget_violation <= CONSTRAINT_TOLERANCE_L
    )

    if is_feasible:
        fitness = base_objective
    else:
        budget_scale = max(available_water_l, 1.0)
        bound_scale = max(total_recommended, 1.0)
        penalty = (
            INFEASIBILITY_BASE_PENALTY
            + BUDGET_PENALTY_WEIGHT * (budget_violation / budget_scale)
            + BOUND_PENALTY_WEIGHT * (bound_violation / bound_scale)
        )
        fitness = base_objective - penalty

    return {
        "fitness": float(fitness),
        "satisfaction_score": float(satisfaction_score),
        "utilization_score": float(utilization_score),
        "budget_violation_l": float(budget_violation),
        "bound_violation_l": float(bound_violation),
        "is_feasible": bool(is_feasible),
    }


def _priority_greedy_allocation(
    upper_bounds: np.ndarray,
    priority_scores: np.ndarray,
    available_water_l: float,
) -> np.ndarray:
    """Allocate water strictly in descending order of priority score."""
    allocation = np.zeros_like(upper_bounds, dtype=float)
    remaining = available_water_l
    order = np.argsort(-priority_scores, kind="mergesort")
    for idx in order:
        if remaining <= 0.0:
            break
        grant = min(float(upper_bounds[idx]), remaining)
        allocation[idx] = grant
        remaining -= grant
    return repair_chromosome(allocation, upper_bounds, available_water_l)


def generate_initial_population(
    decisions: Sequence[IrrigationDecision],
    available_water_l: float,
    pop_size: int,
    rng: Optional[np.random.Generator] = None,
    include_heuristic_seeds: bool = False,
) -> np.ndarray:
    """
    Generate a diverse, strictly feasible initial population of chromosomes.

    By default, generates purely stochastic feasible allocations across varying
    utilisation levels so convergence reflects genuine evolutionary search.
    Set ``include_heuristic_seeds=True`` to include deterministic warm-start seeds.
    """
    validated, supply = _validate_inputs(decisions, available_water_l)
    if isinstance(pop_size, bool) or not isinstance(pop_size, int) or pop_size < 1:
        raise ValueError("pop_size must be a positive integer.")

    generator = rng if rng is not None else np.random.default_rng(DEFAULT_RANDOM_SEED)
    num_genes = len(validated)
    upper_bounds = np.array([d.recommended_water_l for d in validated], dtype=float)
    priority_scores = np.array([d.priority_score for d in validated], dtype=float)
    priority_weights = compute_priority_weights(priority_scores)

    population = np.zeros((pop_size, num_genes), dtype=float)
    total_demand = float(np.sum(upper_bounds))

    if supply <= 0.0 or total_demand <= 0.0:
        return population

    start_idx = 0
    if include_heuristic_seeds:
        weighted_demand = priority_weights * upper_bounds
        wd_sum = float(np.sum(weighted_demand))
        seed_weighted = (
            upper_bounds * (supply / wd_sum) * priority_weights if wd_sum > 0.0 else upper_bounds
        )
        population[0] = repair_chromosome(seed_weighted, upper_bounds, supply)
        start_idx = 1

        if pop_size >= 2:
            ratio = min(1.0, supply / total_demand)
            population[1] = repair_chromosome(upper_bounds * ratio, upper_bounds, supply)
            start_idx = 2

        if pop_size >= 3:
            population[2] = _priority_greedy_allocation(upper_bounds, priority_scores, supply)
            start_idx = 3

    active_indices = np.where(upper_bounds > 0.0)[0]
    target_budget = min(supply, total_demand)
    for i in range(start_idx, pop_size):
        if len(active_indices) == 0:
            break
        if i % 2 == 0:
            weights = generator.dirichlet(np.ones(len(active_indices)))
            budget_fraction = float(generator.uniform(0.15, 1.0))
            candidate = np.zeros(num_genes, dtype=float)
            candidate[active_indices] = weights * target_budget * budget_fraction
        else:
            fill_scale = float(generator.uniform(0.15, 1.0))
            candidate = generator.uniform(0.0, upper_bounds) * fill_scale
        population[i] = repair_chromosome(candidate, upper_bounds, supply)

    return population


def tournament_selection(
    fitness: np.ndarray,
    num_parents: int,
    ga_instance: Any = None,
    tournament_k: int = DEFAULT_TOURNAMENT_K,
    rng: Optional[np.random.Generator] = None,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Select mating parents via k-way tournament selection.

    Compatible with PyGAD custom `parent_selection_type` signature:
    (fitness, num_parents, ga_instance) -> (parents, parent_indices).
    """
    fitness_arr = np.asarray(fitness, dtype=float)
    pop_size = len(fitness_arr)
    if pop_size == 0:
        raise ValueError("Fitness array cannot be empty.")

    if ga_instance is not None:
        population = np.asarray(ga_instance.population, dtype=float)
        k = int(getattr(ga_instance, "_tournament_k", tournament_k))
        generator = getattr(ga_instance, "_rng", None) or rng or np.random.default_rng()
    else:
        population = np.arange(pop_size, dtype=float).reshape(-1, 1)
        k = tournament_k
        generator = rng if rng is not None else np.random.default_rng()

    k = max(1, min(k, pop_size))
    selected_indices = np.empty(num_parents, dtype=int)

    for i in range(num_parents):
        competitors = generator.choice(pop_size, size=k, replace=False)
        winner_local = int(np.argmax(fitness_arr[competitors]))
        selected_indices[i] = int(competitors[winner_local])

    return population[selected_indices].copy(), selected_indices


def arithmetic_crossover(
    parents: np.ndarray,
    offspring_size: tuple[int, int],
    ga_instance: Any = None,
    crossover_probability: float = DEFAULT_CROSSOVER_PROBABILITY,
    rng: Optional[np.random.Generator] = None,
) -> np.ndarray:
    """
    Perform convex arithmetic crossover on real-valued allocation chromosomes.

    Because the constraint set (0 <= x_i <= R_i, sum(x_i) <= W_avail) is convex,
    a convex combination of two feasible parents remains feasible.
    """
    parents_arr = np.asarray(parents, dtype=float)
    num_offspring, num_genes = offspring_size
    if len(parents_arr) == 0:
        raise ValueError("Parents array cannot be empty.")

    if ga_instance is not None:
        prob = float(getattr(ga_instance, "_crossover_prob", crossover_probability))
        generator = getattr(ga_instance, "_rng", None) or rng or np.random.default_rng()
        upper_bounds = getattr(ga_instance, "_upper_bounds", None)
        available_water_l = getattr(ga_instance, "_available_water_l", None)
    else:
        prob = crossover_probability
        generator = rng if rng is not None else np.random.default_rng()
        upper_bounds = None
        available_water_l = None

    offspring = np.empty((num_offspring, num_genes), dtype=float)
    num_parents = len(parents_arr)

    for idx in range(num_offspring):
        p1 = parents_arr[idx % num_parents]
        p2 = parents_arr[(idx + 1) % num_parents]

        if generator.random() <= prob and num_parents >= 2:
            alpha = float(generator.uniform(0.0, 1.0))
            child = alpha * p1 + (1.0 - alpha) * p2
        else:
            child = p1.copy()

        if upper_bounds is not None and available_water_l is not None:
            child = repair_chromosome(child, upper_bounds, available_water_l)

        offspring[idx] = child

    return offspring


def bounded_mutation(
    offspring: np.ndarray,
    ga_instance: Any = None,
    mutation_probability: float = DEFAULT_MUTATION_PROBABILITY,
    sigma_ratio: float = DEFAULT_MUTATION_SIGMA_RATIO,
    upper_bounds: Optional[np.ndarray] = None,
    available_water_l: Optional[float] = None,
    rng: Optional[np.random.Generator] = None,
) -> np.ndarray:
    """
    Apply bounded Gaussian mutation with feasibility repair.

    Selected genes are perturbed by N(0, (sigma_ratio * R_i)^2), clipped to
    [0, R_i], and repaired to obey sum(x_i) <= available_water_l.
    """
    mutated = np.asarray(offspring, dtype=float).copy()

    if ga_instance is not None:
        prob = float(getattr(ga_instance, "_mutation_prob", mutation_probability))
        sigma = float(getattr(ga_instance, "_mutation_sigma_ratio", sigma_ratio))
        bounds = getattr(ga_instance, "_upper_bounds", upper_bounds)
        supply = getattr(ga_instance, "_available_water_l", available_water_l)
        generator = getattr(ga_instance, "_rng", None) or rng or np.random.default_rng()
    else:
        prob = mutation_probability
        sigma = sigma_ratio
        bounds = upper_bounds
        supply = available_water_l
        generator = rng if rng is not None else np.random.default_rng()

    for i in range(mutated.shape[0]):
        mask = generator.random(mutated.shape[1]) <= prob
        if np.any(mask):
            if bounds is not None:
                scales = np.maximum(bounds * sigma, 1e-6)
            else:
                scales = np.maximum(np.abs(mutated[i]) * sigma, 1.0)
            noise = generator.normal(loc=0.0, scale=scales)
            mutated[i, mask] = mutated[i, mask] + noise[mask]

        if bounds is not None and supply is not None:
            mutated[i] = repair_chromosome(mutated[i], bounds, float(supply))
        elif bounds is not None:
            mutated[i] = np.clip(mutated[i], 0.0, bounds)
        else:
            mutated[i] = np.maximum(mutated[i], 0.0)

    return mutated


def _resolve_operator(operator: Any, custom_name: str, custom_fn: Any) -> Any:
    return custom_fn if operator == custom_name else operator


def _compute_convergence_generation(best_history: Sequence[float]) -> int:
    if not best_history:
        return 0
    final_best = best_history[-1]
    initial_best = best_history[0]
    if final_best <= initial_best + CONSTRAINT_TOLERANCE_L:
        return 0
    threshold = initial_best + CONVERGENCE_TARGET_RATIO * (final_best - initial_best)
    for gen_idx, val in enumerate(best_history):
        if val >= threshold - CONSTRAINT_TOLERANCE_L:
            return gen_idx
    return len(best_history) - 1


class GeneticWaterAllocator:
    """PyGAD-powered Genetic Algorithm optimiser for multi-zone water allocation."""

    def __init__(self, config: Optional[GAConfig] = None) -> None:
        self.config = config if config is not None else GAConfig()

    def optimize_with_details(
        self,
        decisions: Sequence[IrrigationDecision],
        available_water_l: float,
    ) -> OptimizationResult:
        """Optimise water allocation across crop zones and return full telemetry."""
        start_time = time.perf_counter()
        validated, supply = _validate_inputs(decisions, available_water_l)

        upper_bounds = np.array([d.recommended_water_l for d in validated], dtype=float)
        priority_scores = np.array([d.priority_score for d in validated], dtype=float)
        priority_weights = compute_priority_weights(priority_scores)
        total_recommended = float(np.sum(upper_bounds))

        # Deterministic analytical shortcuts for degenerate / single-gene cases
        if supply <= 0.0 or total_recommended <= 0.0 or len(validated) == 1:
            if len(validated) == 1:
                best_vec = np.array([min(upper_bounds[0], supply)], dtype=float)
            else:
                best_vec = np.zeros(len(validated), dtype=float)
            best_vec = repair_chromosome(best_vec, upper_bounds, supply)
            metrics = evaluate_chromosome_metrics(
                best_vec, upper_bounds, priority_weights, supply
            )
            elapsed = time.perf_counter() - start_time
            allocations = tuple(
                WaterAllocation(plot_id=d.plot_id, allocated_water_l=float(val))
                for d, val in zip(validated, best_vec)
            )
            fitness_val = float(metrics["fitness"])
            return OptimizationResult(
                allocations=allocations,
                best_fitness=fitness_val,
                satisfaction_score=float(metrics["satisfaction_score"]),
                utilization_score=float(metrics["utilization_score"]),
                total_recommended_l=total_recommended,
                total_allocated_l=math.fsum(best_vec.tolist()),
                available_water_l=supply,
                best_fitness_history=(fitness_val,),
                mean_fitness_history=(fitness_val,),
                generations_run=1,
                convergence_generation=1,
                execution_time_s=elapsed,
                constraints_satisfied=bool(metrics["is_feasible"]),
            )

        rng = np.random.default_rng(self.config.random_seed)
        initial_pop = generate_initial_population(
            validated, supply, self.config.sol_per_pop, rng=rng
        )

        init_fitness = np.array(
            [
                float(
                    evaluate_chromosome_metrics(
                        ind, upper_bounds, priority_weights, supply
                    )["fitness"]
                )
                for ind in initial_pop
            ],
            dtype=float,
        )
        best_history: list[float] = [float(np.max(init_fitness))]
        mean_history: list[float] = [float(np.mean(init_fitness))]

        def fitness_func(
            ga_inst: pygad.GA, solution: np.ndarray, solution_idx: int
        ) -> float:
            del ga_inst, solution_idx
            metrics = evaluate_chromosome_metrics(
                solution, upper_bounds, priority_weights, supply
            )
            return float(metrics["fitness"])

        def on_generation(ga_inst: pygad.GA) -> None:
            gen_fitness = np.asarray(ga_inst.last_generation_fitness, dtype=float)
            best_history.append(float(np.max(gen_fitness)))
            mean_history.append(float(np.mean(gen_fitness)))

        gene_space = [
            {"low": 0.0, "high": float(ub)} if ub > 0.0 else [0.0]
            for ub in upper_bounds
        ]

        parent_selection = _resolve_operator(
            self.config.parent_selection_type, "custom_tournament", tournament_selection
        )
        crossover = _resolve_operator(
            self.config.crossover_type, "custom_arithmetic", arithmetic_crossover
        )
        mutation = _resolve_operator(
            self.config.mutation_type, "custom_bounded", bounded_mutation
        )

        ga_instance = pygad.GA(
            num_generations=self.config.num_generations,
            num_parents_mating=self.config.num_parents_mating,
            fitness_func=fitness_func,
            initial_population=initial_pop,
            num_genes=len(validated),
            gene_type=float,
            gene_space=gene_space,
            parent_selection_type=parent_selection,
            keep_elitism=self.config.keep_elitism,
            K_tournament=self.config.tournament_k,
            crossover_type=crossover,
            crossover_probability=self.config.crossover_probability,
            mutation_type=mutation,
            mutation_probability=self.config.mutation_probability,
            on_generation=on_generation,
            stop_criteria=self.config.stop_criteria,
            suppress_warnings=True,
            random_seed=self.config.random_seed,
        )

        # Attach problem context for custom constraint-preserving operators
        ga_instance._rng = rng
        ga_instance._tournament_k = self.config.tournament_k
        ga_instance._crossover_prob = self.config.crossover_probability
        ga_instance._mutation_prob = self.config.mutation_probability
        ga_instance._mutation_sigma_ratio = self.config.mutation_sigma_ratio
        ga_instance._upper_bounds = upper_bounds
        ga_instance._available_water_l = supply

        ga_instance.run()

        best_solution, _, _ = ga_instance.best_solution(
            pop_fitness=ga_instance.last_generation_fitness
        )
        repaired_solution = repair_chromosome(best_solution, upper_bounds, supply)
        final_metrics = evaluate_chromosome_metrics(
            repaired_solution, upper_bounds, priority_weights, supply
        )

        elapsed = time.perf_counter() - start_time
        allocations = tuple(
            WaterAllocation(plot_id=d.plot_id, allocated_water_l=float(val))
            for d, val in zip(validated, repaired_solution)
        )

        return OptimizationResult(
            allocations=allocations,
            best_fitness=float(final_metrics["fitness"]),
            satisfaction_score=float(final_metrics["satisfaction_score"]),
            utilization_score=float(final_metrics["utilization_score"]),
            total_recommended_l=total_recommended,
            total_allocated_l=math.fsum(repaired_solution.tolist()),
            available_water_l=supply,
            best_fitness_history=tuple(best_history),
            mean_fitness_history=tuple(mean_history),
            generations_run=max(0, len(best_history) - 1),
            convergence_generation=_compute_convergence_generation(best_history),
            execution_time_s=elapsed,
            constraints_satisfied=bool(final_metrics["is_feasible"]),
        )

    def allocate(
        self,
        decisions: Sequence[IrrigationDecision],
        available_water_l: float,
    ) -> list[WaterAllocation]:
        """Return optimised WaterAllocation list matching the shared contract."""
        return list(self.optimize_with_details(decisions, available_water_l).allocations)


def allocate_conventional_proportional(
    decisions: Sequence[IrrigationDecision],
    available_water_l: float,
) -> list[WaterAllocation]:
    """
    Conventional proportional water allocation baseline.

    Scales every zone's recommended water by min(1.0, available_water_l / total_recommended).
    """
    validated, supply = _validate_inputs(decisions, available_water_l)
    upper_bounds = np.array([d.recommended_water_l for d in validated], dtype=float)
    total_recommended = math.fsum(upper_bounds.tolist())

    if supply <= 0.0 or total_recommended <= 0.0:
        allocated = np.zeros_like(upper_bounds)
    else:
        ratio = min(1.0, supply / total_recommended)
        allocated = repair_chromosome(upper_bounds * ratio, upper_bounds, supply)

    return [
        WaterAllocation(plot_id=d.plot_id, allocated_water_l=float(val))
        for d, val in zip(validated, allocated)
    ]


def allocate_conventional_equal_split(
    decisions: Sequence[IrrigationDecision],
    available_water_l: float,
) -> list[WaterAllocation]:
    """
    Conventional equal-split (water-filling) allocation baseline.

    Distributes available water equally across zones capped by each zone's demand.
    """
    validated, supply = _validate_inputs(decisions, available_water_l)
    upper_bounds = np.array([d.recommended_water_l for d in validated], dtype=float)
    allocated = np.zeros_like(upper_bounds)
    remaining = supply
    active = np.where(upper_bounds > 0.0)[0]

    while remaining > CONSTRAINT_TOLERANCE_L and len(active) > 0:
        share = remaining / len(active)
        still_needing = []
        spent = 0.0
        for idx in active:
            room = upper_bounds[idx] - allocated[idx]
            grant = min(room, share)
            allocated[idx] += grant
            spent += grant
            if upper_bounds[idx] - allocated[idx] > CONSTRAINT_TOLERANCE_L:
                still_needing.append(idx)
        if spent <= CONSTRAINT_TOLERANCE_L:
            break
        remaining = max(0.0, remaining - spent)
        active = np.array(still_needing, dtype=int)

    allocated = repair_chromosome(allocated, upper_bounds, supply)
    return [
        WaterAllocation(plot_id=d.plot_id, allocated_water_l=float(val))
        for d, val in zip(validated, allocated)
    ]


def evaluate_allocation_metrics(
    decisions: Sequence[IrrigationDecision],
    allocations: Sequence[WaterAllocation],
    available_water_l: float,
) -> dict[str, float | bool]:
    """Evaluate any allocation result on fitness, coverage, and high-priority protection."""
    validated, supply = _validate_inputs(decisions, available_water_l)
    if isinstance(allocations, (str, bytes)) or not isinstance(allocations, Sequence):
        raise TypeError("allocations must be a sequence of WaterAllocation instances.")
    if len(allocations) != len(validated):
        raise ValueError("allocations and decisions must have the same length.")

    alloc_map: dict[str, float] = {}
    for item in allocations:
        if not isinstance(item, WaterAllocation):
            raise TypeError("All items in allocations must be WaterAllocation instances.")
        if item.plot_id in alloc_map:
            raise ValueError(f"Duplicate plot_id in allocations: {item.plot_id}")
        alloc_map[item.plot_id] = _validate_finite_float(
            item.allocated_water_l, "allocated_water_l"
        )

    ordered_alloc = np.empty(len(validated), dtype=float)
    for idx, dec in enumerate(validated):
        if dec.plot_id not in alloc_map:
            raise ValueError(f"Missing allocation for plot_id: {dec.plot_id}")
        ordered_alloc[idx] = alloc_map[dec.plot_id]

    upper_bounds = np.array([d.recommended_water_l for d in validated], dtype=float)
    priority_scores = np.array([d.priority_score for d in validated], dtype=float)
    priority_weights = compute_priority_weights(priority_scores)
    core = evaluate_chromosome_metrics(ordered_alloc, upper_bounds, priority_weights, supply)

    total_rec = math.fsum(upper_bounds.tolist())
    total_alloc = math.fsum(ordered_alloc.tolist())
    demand_coverage_pct = (total_alloc / total_rec * 100.0) if total_rec > 0.0 else 100.0
    water_shortage_l = max(0.0, total_rec - total_alloc)

    high_indices = [i for i, d in enumerate(validated) if d.priority_level == "High"]
    if high_indices:
        high_rec = math.fsum(upper_bounds[i] for i in high_indices)
        high_alloc = math.fsum(ordered_alloc[i] for i in high_indices)
        high_sat_pct = (high_alloc / high_rec * 100.0) if high_rec > 0.0 else 100.0
        high_shortage_l = max(0.0, high_rec - high_alloc)
    else:
        high_sat_pct = 100.0
        high_shortage_l = 0.0

    return {
        **core,
        "total_recommended_l": float(total_rec),
        "total_allocated_l": float(total_alloc),
        "demand_coverage_pct": float(demand_coverage_pct),
        "water_shortage_l": float(water_shortage_l),
        "high_priority_satisfaction_pct": float(high_sat_pct),
        "high_priority_shortage_l": float(high_shortage_l),
    }


def compare_with_conventional(
    decisions: Sequence[IrrigationDecision],
    available_water_l: float,
    config: Optional[GAConfig] = None,
) -> dict[str, Any]:
    """
    Run GA optimisation alongside conventional baselines and return comparative metrics.
    """
    allocator = GeneticWaterAllocator(config=config)
    ga_result = allocator.optimize_with_details(decisions, available_water_l)
    ga_alloc = list(ga_result.allocations)
    prop_alloc = allocate_conventional_proportional(decisions, available_water_l)
    equal_alloc = allocate_conventional_equal_split(decisions, available_water_l)

    ga_metrics = evaluate_allocation_metrics(decisions, ga_alloc, available_water_l)
    prop_metrics = evaluate_allocation_metrics(decisions, prop_alloc, available_water_l)
    equal_metrics = evaluate_allocation_metrics(decisions, equal_alloc, available_water_l)

    return {
        "ga_result": ga_result,
        "allocations": {
            "genetic_algorithm": ga_alloc,
            "conventional_proportional": prop_alloc,
            "conventional_equal_split": equal_alloc,
        },
        "metrics": {
            "genetic_algorithm": ga_metrics,
            "conventional_proportional": prop_metrics,
            "conventional_equal_split": equal_metrics,
        },
        "satisfaction_gain_vs_proportional": (
            float(ga_metrics["satisfaction_score"])
            - float(prop_metrics["satisfaction_score"])
        ),
        "high_priority_gain_pct_vs_proportional": (
            float(ga_metrics["high_priority_satisfaction_pct"])
            - float(prop_metrics["high_priority_satisfaction_pct"])
        ),
    }


def optimise_water_allocation(
    decisions: Sequence[IrrigationDecision],
    available_water_l: float,
    config: Optional[GAConfig] = None,
) -> list[WaterAllocation]:
    """Module-level helper matching the shared Module 5 contract signature."""
    return GeneticWaterAllocator(config=config).allocate(decisions, available_water_l)


def optimize_water_allocation(
    decisions: Sequence[IrrigationDecision],
    available_water_l: float,
    config: Optional[GAConfig] = None,
) -> list[WaterAllocation]:
    """Alias for optimise_water_allocation."""
    return optimise_water_allocation(decisions, available_water_l, config=config)


if __name__ == "__main__":
    sample_decisions = [
        IrrigationDecision("P001", 90.0, "High", 60.0),
        IrrigationDecision("P002", 75.0, "High", 50.0),
        IrrigationDecision("P003", 45.0, "Medium", 40.0),
        IrrigationDecision("P004", 15.0, "Low", 30.0),
    ]
    sample_supply = 100.0
    comparison = compare_with_conventional(sample_decisions, sample_supply)
    ga_res = comparison["ga_result"]
    ga_m = comparison["metrics"]["genetic_algorithm"]
    prop_m = comparison["metrics"]["conventional_proportional"]

    print("=" * 65)
    print("MODULE 5: GENETIC ALGORITHM WATER ALLOCATION DEMO")
    print("=" * 65)
    print(f"Available Water: {sample_supply:.2f} L | Total Demand: {ga_res.total_recommended_l:.2f} L")
    print("-" * 65)
    for dec, alloc in zip(sample_decisions, ga_res.allocations):
        print(
            f"  {dec.plot_id} ({dec.priority_level:<6}, P={dec.priority_score:4.1f}): "
            f"Rec={dec.recommended_water_l:5.1f} L -> GA={alloc.allocated_water_l:6.2f} L"
        )
    print("-" * 65)
    print(f"Total Allocated      : {ga_res.total_allocated_l:.2f} L (Feasible={ga_res.constraints_satisfied})")
    print(f"GA Satisfaction      : {ga_m['satisfaction_score']:.4f} (High-Priority={ga_m['high_priority_satisfaction_pct']:.2f}%)")
    print(f"Proportional Baseline: {prop_m['satisfaction_score']:.4f} (High-Priority={prop_m['high_priority_satisfaction_pct']:.2f}%)")
    print(f"Generations / Time   : {ga_res.generations_run} gens | {ga_res.execution_time_s * 1000:.2f} ms")
    print("=" * 65)
