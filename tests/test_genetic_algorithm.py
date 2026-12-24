"""
Unit and integration tests for Module 5 (Genetic Algorithm water allocation).
"""

import math
from pathlib import Path
import sys

if __name__ == "__main__" and __package__ is None:
    _project_root = str(Path(__file__).resolve().parent.parent)
    if _project_root not in sys.path:
        sys.path.insert(0, _project_root)

import numpy as np
import pytest

from config.scenario_config import get_scenario_config
from modules.contracts import CropPlot, IrrigationDecision, WaterAllocation, WaterPrediction
from modules.fuzzy_logic import evaluate_all_plots
from modules.genetic_algorithm import (
    GAConfig,
    GeneticWaterAllocator,
    OptimizationResult,
    allocate_conventional_equal_split,
    allocate_conventional_proportional,
    arithmetic_crossover,
    bounded_mutation,
    compare_with_conventional,
    compute_priority_weights,
    evaluate_allocation_metrics,
    evaluate_chromosome_metrics,
    generate_initial_population,
    optimise_water_allocation,
    optimize_water_allocation,
    repair_chromosome,
    tournament_selection,
)
from modules.simulator import EnvironmentalSimulator


def _make_decisions() -> list[IrrigationDecision]:
    return [
        IrrigationDecision("P001", 90.0, "High", 60.0),
        IrrigationDecision("P002", 75.0, "High", 50.0),
        IrrigationDecision("P003", 45.0, "Medium", 40.0),
        IrrigationDecision("P004", 15.0, "Low", 30.0),
    ]


def test_output_contract_preserves_plot_ids_and_order() -> None:
    decisions = _make_decisions()
    allocations = optimise_water_allocation(decisions, available_water_l=100.0)

    assert len(allocations) == len(decisions)
    assert all(isinstance(item, WaterAllocation) for item in allocations)
    assert [a.plot_id for a in allocations] == ["P001", "P002", "P003", "P004"]
    assert optimize_water_allocation(decisions, 100.0) == allocations


@pytest.mark.parametrize(
    "available_water_l",
    [0.0, 25.0, 33.3333333333333, 100.0, 180.0, 500.0],
)
def test_water_allocation_constraints_strictly_satisfied(available_water_l: float) -> None:
    decisions = _make_decisions()
    allocations = optimise_water_allocation(decisions, available_water_l)

    for dec, alloc in zip(decisions, allocations):
        assert math.isfinite(alloc.allocated_water_l)
        assert alloc.allocated_water_l >= 0.0
        assert alloc.allocated_water_l <= dec.recommended_water_l + 1e-12

    total_allocated = math.fsum(a.allocated_water_l for a in allocations)
    assert total_allocated <= available_water_l


def test_zero_supply_and_zero_demand_edge_cases() -> None:
    decisions = _make_decisions()
    zero_supply = optimise_water_allocation(decisions, available_water_l=0.0)
    assert all(a.allocated_water_l == 0.0 for a in zero_supply)

    zero_demand_decisions = [
        IrrigationDecision("Z1", 10.0, "Low", 0.0),
        IrrigationDecision("Z2", 20.0, "Low", 0.0),
    ]
    zero_demand_res = GeneticWaterAllocator().optimize_with_details(
        zero_demand_decisions, available_water_l=100.0
    )
    assert all(a.allocated_water_l == 0.0 for a in zero_demand_res.allocations)
    assert zero_demand_res.constraints_satisfied is True
    assert zero_demand_res.satisfaction_score == pytest.approx(1.0)


def test_single_zone_analytical_optimum() -> None:
    single = [IrrigationDecision("P001", 85.0, "High", 75.0)]
    res_scarce = GeneticWaterAllocator().optimize_with_details(single, available_water_l=40.0)
    assert res_scarce.allocations[0].allocated_water_l == pytest.approx(40.0)
    assert res_scarce.constraints_satisfied is True

    res_abundant = GeneticWaterAllocator().optimize_with_details(single, available_water_l=120.0)
    assert res_abundant.allocations[0].allocated_water_l == pytest.approx(75.0)
    assert res_abundant.satisfaction_score == pytest.approx(1.0)


def test_abundant_water_satisfies_full_recommended_demand() -> None:
    decisions = _make_decisions()
    result = GeneticWaterAllocator().optimize_with_details(decisions, available_water_l=250.0)

    for dec, alloc in zip(decisions, result.allocations):
        assert alloc.allocated_water_l == pytest.approx(dec.recommended_water_l, rel=0.02, abs=0.5)
    assert result.satisfaction_score > 0.99
    assert result.constraints_satisfied is True


def test_priority_differentiation_under_scarcity() -> None:
    decisions = [
        IrrigationDecision("HIGH", 92.0, "High", 50.0),
        IrrigationDecision("MED", 50.0, "Medium", 50.0),
        IrrigationDecision("LOW", 12.0, "Low", 50.0),
    ]
    allocs = optimise_water_allocation(decisions, available_water_l=75.0)
    ratios = [a.allocated_water_l / d.recommended_water_l for a, d in zip(allocs, decisions)]

    assert ratios[0] > ratios[1] > ratios[2]


def test_initial_population_feasibility_and_seeding() -> None:
    decisions = _make_decisions()
    rng = np.random.default_rng(42)

    pop_random = generate_initial_population(
        decisions, available_water_l=100.0, pop_size=25, rng=rng, include_heuristic_seeds=False
    )
    pop_seeded = generate_initial_population(
        decisions, available_water_l=100.0, pop_size=25, rng=rng, include_heuristic_seeds=True
    )

    upper = np.array([d.recommended_water_l for d in decisions])
    for pop in (pop_random, pop_seeded):
        assert pop.shape == (25, 4)
        for row in pop:
            assert np.all(row >= 0.0)
            assert np.all(row <= upper + 1e-12)
            assert math.fsum(row.tolist()) <= 100.0


def test_repair_chromosome_enforces_bounds_and_budget() -> None:
    upper = np.array([60.0, 50.0, 40.0, 30.0])
    raw = np.array([-10.0, 80.0, 45.0, 25.0])
    repaired = repair_chromosome(raw, upper, available_water_l=70.0)

    assert np.all(repaired >= 0.0)
    assert np.all(repaired <= upper)
    assert math.fsum(repaired.tolist()) <= 70.0


def test_fitness_penalizes_infeasible_chromosomes() -> None:
    upper = np.array([60.0, 50.0, 40.0, 30.0])
    weights = compute_priority_weights(np.array([90.0, 75.0, 45.0, 15.0]))
    feasible = evaluate_chromosome_metrics(
        np.array([40.0, 30.0, 20.0, 10.0]), upper, weights, available_water_l=100.0
    )
    over_budget = evaluate_chromosome_metrics(
        np.array([60.0, 50.0, 40.0, 30.0]), upper, weights, available_water_l=100.0
    )
    negative_gene = evaluate_chromosome_metrics(
        np.array([-5.0, 40.0, 30.0, 20.0]), upper, weights, available_water_l=100.0
    )

    assert feasible["is_feasible"] is True
    assert over_budget["is_feasible"] is False
    assert negative_gene["is_feasible"] is False
    assert feasible["fitness"] > 0.0
    assert over_budget["fitness"] < 0.0
    assert negative_gene["fitness"] < 0.0
    assert feasible["fitness"] > over_budget["fitness"]


def test_custom_operators_standalone_and_pygad_builtins() -> None:
    rng = np.random.default_rng(7)
    fitness = np.array([0.1, 0.9, 0.4, 0.8, 0.2, 0.7])
    parents, indices = tournament_selection(fitness, num_parents=4, tournament_k=3, rng=rng)
    assert parents.shape == (4, 1)
    assert len(indices) == 4

    upper = np.array([60.0, 50.0, 40.0, 30.0])
    p_matrix = np.array([
        [40.0, 30.0, 20.0, 10.0],
        [50.0, 35.0, 15.0, 0.0],
    ])
    children = arithmetic_crossover(p_matrix, (6, 4), crossover_probability=1.0, rng=rng)
    assert children.shape == (6, 4)
    assert np.all(children >= 0.0)
    assert np.all(np.sum(children, axis=1) <= 100.0 + 1e-9)

    mutated = bounded_mutation(
        children,
        mutation_probability=1.0,
        sigma_ratio=0.25,
        upper_bounds=upper,
        available_water_l=100.0,
        rng=rng,
    )
    assert mutated.shape == (6, 4)
    assert np.all(mutated >= 0.0)
    assert np.all(mutated <= upper + 1e-12)
    for row in mutated:
        assert math.fsum(row.tolist()) <= 100.0

    # Also verify PyGAD built-in operators work cleanly with the allocator
    builtin_cfg = GAConfig(
        num_generations=30,
        sol_per_pop=20,
        num_parents_mating=10,
        parent_selection_type="sss",
        crossover_type="single_point",
        mutation_type="random",
    )
    res = GeneticWaterAllocator(builtin_cfg).optimize_with_details(_make_decisions(), 100.0)
    assert res.constraints_satisfied is True
    assert res.total_allocated_l <= 100.0


def test_reproducibility_and_monotonic_convergence() -> None:
    decisions = _make_decisions()
    cfg = GAConfig(num_generations=60, stop_criteria=None, random_seed=42)

    run1 = GeneticWaterAllocator(cfg).optimize_with_details(decisions, 100.0)
    run2 = GeneticWaterAllocator(cfg).optimize_with_details(decisions, 100.0)

    assert isinstance(run1, OptimizationResult)
    assert run1.allocations == run2.allocations
    assert run1.best_fitness == pytest.approx(run2.best_fitness)
    assert len(run1.best_fitness_history) == 61
    assert len(run1.mean_fitness_history) == 61

    # Elitism keeps best fitness non-decreasing across generations
    for prev, curr in zip(run1.best_fitness_history, run1.best_fitness_history[1:]):
        assert curr >= prev - 1e-12
    assert run1.best_fitness_history[-1] >= run1.best_fitness_history[0]


def test_ga_outperforms_conventional_baselines_under_scarcity() -> None:
    decisions = _make_decisions()
    comparison = compare_with_conventional(decisions, available_water_l=100.0)

    ga_metrics = comparison["metrics"]["genetic_algorithm"]
    prop_metrics = comparison["metrics"]["conventional_proportional"]
    equal_metrics = comparison["metrics"]["conventional_equal_split"]

    assert ga_metrics["satisfaction_score"] > prop_metrics["satisfaction_score"]
    assert ga_metrics["satisfaction_score"] > equal_metrics["satisfaction_score"]
    assert (
        ga_metrics["high_priority_satisfaction_pct"]
        > prop_metrics["high_priority_satisfaction_pct"]
    )
    assert comparison["satisfaction_gain_vs_proportional"] > 0.0
    assert comparison["high_priority_gain_pct_vs_proportional"] > 0.0


@pytest.mark.parametrize("scenario_id", ["backyard", "medium", "large"])
def test_integration_with_fuzzy_logic_and_simulator_across_scenarios(scenario_id: str) -> None:
    cfg = get_scenario_config(scenario_id)
    total_area = cfg["default_area_m2"]
    available_water = cfg["default_water_l"]
    zone_area = total_area / 4.0

    # Create heterogeneous moisture conditions across 4 crops
    plots = [
        CropPlot("P001", "Rice", zone_area, 12.0, 0.0, 32.0, 68.0),
        CropPlot("P002", "Corn", zone_area, 20.0, 0.0, 31.0, 66.0),
        CropPlot("P003", "Tomato", zone_area, 30.0, 0.0, 30.0, 72.0),
        CropPlot("P004", "Chilli", zone_area, 40.0, 0.0, 29.0, 75.0),
    ]
    predictions = [
        WaterPrediction("P001", zone_area * 9.0),
        WaterPrediction("P002", zone_area * 7.0),
        WaterPrediction("P003", zone_area * 5.0),
        WaterPrediction("P004", zone_area * 3.0),
    ]

    decisions = evaluate_all_plots(plots, predictions)
    # Apply scarce supply (~50% of default supply) to trigger multi-crop trade-off
    scarce_supply = available_water * 0.5
    allocations = optimise_water_allocation(decisions, scarce_supply)

    sim = EnvironmentalSimulator(available_water_l=scarce_supply)
    for plot in plots:
        sim.add_plot(plot)
    for alloc in allocations:
        sim.consume_water(alloc.allocated_water_l)

    summary = sim.get_water_summary()
    assert summary["used_water_l"] <= scarce_supply
    assert summary["remaining_water_l"] >= 0.0


def test_validation_errors() -> None:
    valid = _make_decisions()

    with pytest.raises(TypeError):
        optimise_water_allocation("invalid", 100.0)  # type: ignore[arg-type]

    with pytest.raises(ValueError, match="At least one"):
        optimise_water_allocation([], 100.0)

    with pytest.raises(ValueError, match="negative"):
        optimise_water_allocation(valid, -5.0)

    with pytest.raises(ValueError, match="finite"):
        optimise_water_allocation(valid, float("nan"))

    with pytest.raises(ValueError, match="finite"):
        optimise_water_allocation(valid, True)  # type: ignore[arg-type]

    with pytest.raises(TypeError):
        optimise_water_allocation(["not-a-decision"], 100.0)  # type: ignore[list-item]

    with pytest.raises(ValueError, match="Duplicate plot_id"):
        optimise_water_allocation([valid[0], valid[0]], 100.0)

    with pytest.raises(ValueError, match="priority_score"):
        optimise_water_allocation(
            [IrrigationDecision("P001", 120.0, "High", 50.0)], 100.0
        )

    with pytest.raises(ValueError, match="priority_level"):
        optimise_water_allocation(
            [IrrigationDecision("P001", 80.0, "Urgent", 50.0)], 100.0
        )

    with pytest.raises(ValueError, match="recommended_water_l"):
        optimise_water_allocation(
            [IrrigationDecision("P001", 80.0, "High", -10.0)], 100.0
        )

    with pytest.raises(ValueError):
        GAConfig(num_generations=0)

    with pytest.raises(ValueError):
        GAConfig(sol_per_pop=2)

    with pytest.raises(ValueError):
        GAConfig(crossover_probability=1.5)

    prop_alloc = allocate_conventional_proportional(valid, 100.0)
    with pytest.raises(ValueError, match="same length"):
        evaluate_allocation_metrics(valid, prop_alloc[:-1], 100.0)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
