"""
Demonstration and performance evaluation script for Module 5 (Genetic Algorithm).

Runs multi-crop water allocation optimisation across farming scenarios, compares
GA optimisation against conventional proportional and equal-split allocation,
evaluates multi-seed stability and runtime performance, and exports report-ready
charts to assets/genetic_algorithm/.
"""

from __future__ import annotations

from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import matplotlib

matplotlib.use("Agg")
import matplotlib.patches as patches
import matplotlib.pyplot as plt
import numpy as np

from config.scenario_config import SCENARIO_CONFIG
from modules.contracts import CropPlot, IrrigationDecision, WaterPrediction
from modules.fuzzy_logic import evaluate_all_plots
from modules.genetic_algorithm import (
    GAConfig,
    GeneticWaterAllocator,
    compare_with_conventional,
)

OUTPUT_DIR = PROJECT_ROOT / "assets" / "genetic_algorithm"


def build_scenario_decisions(
    scenario_id: str,
) -> tuple[list[CropPlot], list[IrrigationDecision], float]:
    """Create heterogeneous 4-crop plots and Module 4 fuzzy decisions for a scenario."""
    cfg = SCENARIO_CONFIG[scenario_id]
    zone_area = cfg["default_area_m2"] / 4.0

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
    total_rec = sum(d.recommended_water_l for d in decisions)
    scarce_supply = total_rec * 0.50
    return plots, decisions, scarce_supply


def build_eight_zone_benchmark() -> tuple[list[IrrigationDecision], float]:
    """Create an 8-zone multi-crop benchmark under 50% water scarcity."""
    decisions = [
        IrrigationDecision("Z1-Rice-Dry", 92.0, "High", 120.0),
        IrrigationDecision("Z2-Corn-Dry", 84.0, "High", 100.0),
        IrrigationDecision("Z3-Tomato-Dry", 78.0, "High", 90.0),
        IrrigationDecision("Z4-Rice-Mod", 62.0, "Medium", 80.0),
        IrrigationDecision("Z5-Chilli-Mod", 50.0, "Medium", 70.0),
        IrrigationDecision("Z6-Corn-Mod", 42.0, "Medium", 60.0),
        IrrigationDecision("Z7-Tomato-Wet", 22.0, "Low", 45.0),
        IrrigationDecision("Z8-Chilli-Wet", 12.0, "Low", 35.0),
    ]
    available_water_l = 300.0  # 50% of 600 L total recommended
    return decisions, available_water_l


def plot_convergence_graphs(out_path: Path) -> None:
    """Plot single-run convergence across scenarios and multi-seed 8-zone stability."""
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))

    # Subplot 1: Best & Mean Fitness across generations on 8-zone benchmark
    bench_decisions, bench_supply = build_eight_zone_benchmark()
    cfg_full = GAConfig(num_generations=80, stop_criteria=None, random_seed=42)
    result = GeneticWaterAllocator(cfg_full).optimize_with_details(
        bench_decisions, bench_supply
    )
    gens = np.arange(len(result.best_fitness_history))

    axes[0].plot(
        gens,
        result.best_fitness_history,
        color="#1b7837",
        linewidth=2.2,
        label="Best Fitness",
    )
    axes[0].plot(
        gens,
        result.mean_fitness_history,
        color="#2166ac",
        linewidth=1.8,
        linestyle="--",
        label="Population Mean Fitness",
    )
    axes[0].axvline(
        result.convergence_generation,
        color="#d95f02",
        linestyle=":",
        linewidth=1.5,
        label=f"99% Convergence (Gen {result.convergence_generation})",
    )
    axes[0].set_title("GA Convergence Curve (8-Zone Benchmark, 50% Supply)")
    axes[0].set_xlabel("Generation")
    axes[0].set_ylabel("Fitness Score F(x)")
    axes[0].set_ylim(0.25, 1.0)
    axes[0].grid(alpha=0.3)
    axes[0].legend(loc="lower right")

    # Subplot 2: Multi-seed stability across 10 independent seeds
    seeds = list(range(10, 20))
    all_best = []
    for seed in seeds:
        seed_cfg = GAConfig(num_generations=80, stop_criteria=None, random_seed=seed)
        seed_res = GeneticWaterAllocator(seed_cfg).optimize_with_details(
            bench_decisions, bench_supply
        )
        all_best.append(seed_res.best_fitness_history)

    best_matrix = np.array(all_best)
    mean_curve = np.mean(best_matrix, axis=0)
    min_curve = np.min(best_matrix, axis=0)
    max_curve = np.max(best_matrix, axis=0)

    axes[1].fill_between(
        gens, min_curve, max_curve, color="#74add1", alpha=0.35, label="Min-Max Range (10 Seeds)"
    )
    axes[1].plot(
        gens, mean_curve, color="#053061", linewidth=2.2, label="Mean Best Fitness (10 Seeds)"
    )
    axes[1].set_title("Multi-Seed Stability Analysis (10 Independent Runs)")
    axes[1].set_xlabel("Generation")
    axes[1].set_ylabel("Best Fitness Score F(x)")
    axes[1].set_ylim(0.75, 0.92)
    axes[1].grid(alpha=0.3)
    axes[1].legend(loc="lower right")

    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def plot_allocation_comparison(out_path: Path) -> None:
    """Plot per-zone allocation and scarcity sensitivity vs conventional baselines."""
    _, decisions, scarce_supply = build_scenario_decisions("medium")
    comp = compare_with_conventional(decisions, scarce_supply)

    labels = [
        f"{p.plot_id} {p.crop_type}\n({d.priority_level}, P={d.priority_score:.0f})"
        for p, d in zip(
            [
                CropPlot("P001", "Rice", 1.0, 12.0, 0.0, 32.0, 68.0),
                CropPlot("P002", "Corn", 1.0, 20.0, 0.0, 31.0, 66.0),
                CropPlot("P003", "Tomato", 1.0, 30.0, 0.0, 30.0, 72.0),
                CropPlot("P004", "Chilli", 1.0, 40.0, 0.0, 29.0, 75.0),
            ],
            decisions,
        )
    ]
    rec_vals = [d.recommended_water_l for d in decisions]
    ga_vals = [a.allocated_water_l for a in comp["allocations"]["genetic_algorithm"]]
    prop_vals = [a.allocated_water_l for a in comp["allocations"]["conventional_proportional"]]
    equal_vals = [a.allocated_water_l for a in comp["allocations"]["conventional_equal_split"]]

    fig, axes = plt.subplots(1, 2, figsize=(13.5, 5.2))

    x = np.arange(len(labels))
    width = 0.2
    axes[0].bar(x - 1.5 * width, rec_vals, width, label="Recommended Demand", color="#bdbdbd")
    axes[0].bar(x - 0.5 * width, ga_vals, width, label="GA Optimised", color="#1b7837")
    axes[0].bar(x + 0.5 * width, prop_vals, width, label="Conventional Proportional", color="#2166ac")
    axes[0].bar(x + 1.5 * width, equal_vals, width, label="Conventional Equal-Split", color="#d95f02")
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(labels, fontsize=9)
    axes[0].set_ylabel("Water Volume (L)")
    axes[0].set_title(f"Medium Farm Zone Allocation (Supply = {scarce_supply:.0f} L, 50% Scarcity)")
    axes[0].grid(axis="y", alpha=0.3)
    axes[0].legend(fontsize=8.5)

    # Subplot 2: High-Priority Crop Satisfaction across supply ratios
    total_rec = sum(rec_vals)
    supply_ratios = [0.25, 0.40, 0.55, 0.70, 0.85, 1.00]
    ga_hp, prop_hp, eq_hp = [], [], []
    for ratio in supply_ratios:
        c = compare_with_conventional(decisions, total_rec * ratio)
        ga_hp.append(c["metrics"]["genetic_algorithm"]["high_priority_satisfaction_pct"])
        prop_hp.append(c["metrics"]["conventional_proportional"]["high_priority_satisfaction_pct"])
        eq_hp.append(c["metrics"]["conventional_equal_split"]["high_priority_satisfaction_pct"])

    pct_labels = [int(r * 100) for r in supply_ratios]
    axes[1].plot(pct_labels, ga_hp, marker="o", linewidth=2.2, color="#1b7837", label="GA Optimised")
    axes[1].plot(pct_labels, prop_hp, marker="s", linewidth=2.0, color="#2166ac", label="Conventional Proportional")
    axes[1].plot(pct_labels, eq_hp, marker="^", linewidth=2.0, color="#d95f02", label="Conventional Equal-Split")
    axes[1].set_title("High-Priority Crop Protection Across Water Scarcity Levels")
    axes[1].set_xlabel("Available Water (% of Total Recommended Demand)")
    axes[1].set_ylabel("High-Priority Demand Satisfaction (%)")
    axes[1].set_ylim(0, 105)
    axes[1].grid(alpha=0.3)
    axes[1].legend(loc="lower right")

    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def plot_ga_flowchart(out_path: Path) -> None:
    """Render a clean, report-ready Genetic Algorithm flowchart."""
    fig, ax = plt.subplots(figsize=(11, 10.5))
    ax.set_xlim(0, 12.5)
    ax.set_ylim(1.8, 14.3)
    ax.axis("off")

    def draw_box(
        cx: float, cy: float, w: float, h: float, text: str, fc: str, rounded: bool = False
    ) -> None:
        style = "round,pad=0.08,rounding_size=0.32" if rounded else "round,pad=0.08,rounding_size=0.12"
        box = patches.FancyBboxPatch(
            (cx - w / 2, cy - h / 2),
            w,
            h,
            boxstyle=style,
            facecolor=fc,
            edgecolor="#263238",
            linewidth=1.4,
        )
        ax.add_patch(box)
        ax.text(cx, cy, text, ha="center", va="center", fontsize=9.3, color="#111111")

    def draw_arrow(
        x1: float, y1: float, x2: float, y2: float, label: str = "", label_offset: tuple[float, float] = (0.2, 0.0)
    ) -> None:
        ax.annotate(
            "",
            xy=(x2, y2),
            xytext=(x1, y1),
            arrowprops={"arrowstyle": "->", "color": "#263238", "lw": 1.5},
        )
        if label:
            ax.text(
                (x1 + x2) / 2 + label_offset[0],
                (y1 + y2) / 2 + label_offset[1],
                label,
                fontsize=9.0,
                color="#37474f",
                va="center",
                ha="center",
            )

    ax.text(
        6.25,
        13.95,
        "Module 5: Genetic Algorithm Water Allocation Flowchart",
        ha="center",
        va="center",
        fontsize=13.0,
        fontweight="bold",
        color="#102027",
    )

    main_x = 4.2
    loop_x = 10.0

    draw_box(
        main_x,
        13.1,
        5.2,
        0.75,
        "Start: Receive IrrigationDecision[] & Available Water W_avail",
        "#e3f2fd",
        rounded=True,
    )
    draw_arrow(main_x, 12.64, main_x, 12.22)

    draw_box(
        main_x,
        11.75,
        5.4,
        0.78,
        "Validate Inputs & Extract Bounds [0, R_i] & Priority Weights w_i",
        "#f1f8e9",
    )
    draw_arrow(main_x, 11.28, main_x, 10.86)

    draw_box(
        main_x,
        10.35,
        5.4,
        0.85,
        "Generate Initial Feasible Population (Size N_pop)\n(0 <= x_i <= R_i, sum(x_i) <= W_avail)",
        "#fff8e1",
    )
    draw_arrow(main_x, 9.84, main_x, 9.25)

    draw_box(
        main_x,
        8.7,
        5.4,
        0.9,
        "Evaluate Fitness F(x): Priority Satisfaction S(x) + Utilisation U(x)\nApply Penalty if Constraints Violated",
        "#e8f5e9",
    )
    draw_arrow(main_x, 8.17, main_x, 7.55)

    # Decision diamond
    diamond = patches.Polygon(
        [(main_x, 7.55), (main_x + 2.0, 6.7), (main_x, 5.85), (main_x - 2.0, 6.7)],
        closed=True,
        facecolor="#fce4ec",
        edgecolor="#263238",
        linewidth=1.4,
    )
    ax.add_patch(diamond)
    ax.text(
        main_x,
        6.7,
        "Stopping Criteria Met?\n(Max Gen or Saturated)",
        ha="center",
        va="center",
        fontsize=9.2,
    )

    # Yes branch -> down
    draw_arrow(main_x, 5.85, main_x, 5.1, label="Yes", label_offset=(0.35, 0.0))
    draw_box(
        main_x,
        4.55,
        5.4,
        0.88,
        "Repair Best Chromosome & Verify Constraints\n(fsum(x) <= W_avail, 0 <= x_i <= R_i)",
        "#ede7f6",
    )
    draw_arrow(main_x, 4.03, main_x, 3.48)
    draw_box(
        main_x,
        3.0,
        5.2,
        0.75,
        "End: Return WaterAllocation[] & Telemetry",
        "#e3f2fd",
        rounded=True,
    )

    # No branch -> right into evolutionary operators
    draw_arrow(main_x + 2.0, 6.7, loop_x - 1.78, 6.7, label="No", label_offset=(0.0, 0.22))

    draw_box(
        loop_x,
        6.7,
        3.4,
        0.92,
        "Elitism (Keep Top 2)\n& k-Tournament Selection",
        "#fff3e0",
    )
    draw_arrow(loop_x, 7.24, loop_x, 7.76)

    draw_box(
        loop_x,
        8.3,
        3.4,
        0.92,
        "Arithmetic Crossover\n(Convex Blend + Repair)",
        "#fff3e0",
    )
    draw_arrow(loop_x, 8.84, loop_x, 9.36)

    draw_box(
        loop_x,
        9.9,
        3.4,
        0.92,
        "Bounded Gaussian\nMutation + Repair",
        "#fff3e0",
    )

    # Clean orthogonal return channel from Mutation -> Evaluate Fitness
    ax.plot([loop_x - 1.78, 7.5], [9.9, 9.9], color="#263238", lw=1.5)
    ax.plot([7.5, 7.5], [9.9, 8.7], color="#263238", lw=1.5)
    draw_arrow(7.5, 8.7, main_x + 2.78, 8.7)

    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def run_benchmark_report() -> None:
    print("=" * 78)
    print("SMART IRRIGATION SIMULATOR - MODULE 5 (GENETIC ALGORITHM) EVALUATION")
    print("=" * 78)

    for scenario_id in ("backyard", "medium", "large"):
        cfg = SCENARIO_CONFIG[scenario_id]
        plots, decisions, scarce_supply = build_scenario_decisions(scenario_id)
        comp = compare_with_conventional(decisions, scarce_supply)
        ga_res = comp["ga_result"]
        ga_m = comp["metrics"]["genetic_algorithm"]
        prop_m = comp["metrics"]["conventional_proportional"]
        eq_m = comp["metrics"]["conventional_equal_split"]

        print(f"\nScenario: {cfg['name']} ({cfg['default_area_m2']:.0f} m2) | Supply = {scarce_supply:.2f} L")
        print("-" * 78)
        for plot, dec, alloc in zip(plots, decisions, comp["allocations"]["genetic_algorithm"]):
            pct = (alloc.allocated_water_l / dec.recommended_water_l * 100.0) if dec.recommended_water_l > 0 else 100.0
            print(
                f"  {plot.plot_id} ({plot.crop_type:<6}, Soil {plot.soil_moisture_pct:4.1f}%, "
                f"P={dec.priority_score:5.1f} {dec.priority_level:<6}): "
                f"Rec={dec.recommended_water_l:8.2f} L -> GA={alloc.allocated_water_l:8.2f} L ({pct:5.1f}%)"
            )
        print(
            f"  Metrics | GA Satisfaction={ga_m['satisfaction_score']:.4f} | "
            f"Prop Satisfaction={prop_m['satisfaction_score']:.4f} | "
            f"Equal Satisfaction={eq_m['satisfaction_score']:.4f}"
        )
        print(
            f"  High-Priority Protection | GA={ga_m['high_priority_satisfaction_pct']:.2f}% | "
            f"Prop={prop_m['high_priority_satisfaction_pct']:.2f}% | "
            f"Gain=+{comp['high_priority_gain_pct_vs_proportional']:.2f} pp"
        )
        print(
            f"  Performance | Gens={ga_res.generations_run}, ConvGen={ga_res.convergence_generation}, "
            f"Time={ga_res.execution_time_s * 1000:.2f} ms, Feasible={ga_res.constraints_satisfied}"
        )

    # Multi-seed stability on 8-zone benchmark
    bench_decisions, bench_supply = build_eight_zone_benchmark()
    seed_results = [
        GeneticWaterAllocator(GAConfig(num_generations=80, stop_criteria=None, random_seed=s)).optimize_with_details(
            bench_decisions, bench_supply
        )
        for s in range(10, 20)
    ]
    fitness_vals = np.array([r.best_fitness for r in seed_results])
    times_ms = np.array([r.execution_time_s * 1000.0 for r in seed_results])
    conv_gens = np.array([r.convergence_generation for r in seed_results])
    bench_comp = compare_with_conventional(bench_decisions, bench_supply)

    print("\n8-Zone Benchmark (10 Seeds, 80 Generations, 50% Supply = 300.0 L)")
    print("-" * 78)
    print(
        f"  Final Fitness: mean={np.mean(fitness_vals):.5f}, std={np.std(fitness_vals):.6f}, "
        f"min={np.min(fitness_vals):.5f}, max={np.max(fitness_vals):.5f}"
    )
    print(
        f"  Convergence Gen (99%): mean={np.mean(conv_gens):.1f} | "
        f"Runtime: mean={np.mean(times_ms):.2f} ms"
    )
    print(
        f"  High-Priority Satisfaction: GA={bench_comp['metrics']['genetic_algorithm']['high_priority_satisfaction_pct']:.2f}% "
        f"vs Proportional={bench_comp['metrics']['conventional_proportional']['high_priority_satisfaction_pct']:.2f}% "
        f"(+{bench_comp['high_priority_gain_pct_vs_proportional']:.2f} pp)"
    )


def main() -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    run_benchmark_report()
    plot_convergence_graphs(OUTPUT_DIR / "convergence_graph.png")
    plot_allocation_comparison(OUTPUT_DIR / "allocation_comparison.png")
    plot_ga_flowchart(OUTPUT_DIR / "ga_flowchart.png")
    print(f"\nExported charts to {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
