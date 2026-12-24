"""
Demonstration script for Module 4 (Fuzzy Logic Irrigation Decisions).

Runs sample crop plots across farming scenarios, prints fuzzification and
defuzzification results, and exports report-ready charts to assets/fuzzy_logic/.
"""

from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from config.fuzzy_config import PRIORITY_LOW_MAX, PRIORITY_MEDIUM_MAX
from config.scenario_config import SCENARIO_CONFIG
from config.settings import DEFAULT_FIELD_CAPACITY_PCT
from modules.contracts import CropPlot, WaterPrediction
from modules.fuzzy_logic import FuzzyIrrigationController

OUTPUT_DIR = PROJECT_ROOT / "assets" / "fuzzy_logic"


def plot_input_mfs(controller: FuzzyIrrigationController, out_path: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))

    for term in controller.soil_moisture.terms:
        axes[0].plot(
            controller.soil_moisture.universe,
            controller.soil_moisture[term].mf,
            linewidth=2,
            label=term.capitalize(),
        )
    axes[0].axvline(
        DEFAULT_FIELD_CAPACITY_PCT,
        color="gray",
        linestyle="--",
        linewidth=1.2,
        label=f"Field Capacity ({DEFAULT_FIELD_CAPACITY_PCT:.0f}%)",
    )
    axes[0].set_title("Input 1: Soil Moisture (%)")
    axes[0].set_xlabel("Volumetric Soil Moisture (%)")
    axes[0].set_ylabel("Membership Degree")
    axes[0].set_ylim(-0.05, 1.08)
    axes[0].grid(alpha=0.3)
    axes[0].legend()

    for term in controller.demand_mm.terms:
        axes[1].plot(
            controller.demand_mm.universe,
            controller.demand_mm[term].mf,
            linewidth=2,
            label=term.capitalize(),
        )
    axes[1].set_title("Input 2: Area-Normalised Demand (mm/day)")
    axes[1].set_xlabel("Predicted Water Demand (mm/day)")
    axes[1].set_ylabel("Membership Degree")
    axes[1].set_ylim(-0.05, 1.08)
    axes[1].grid(alpha=0.3)
    axes[1].legend()

    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def plot_output_mfs(controller: FuzzyIrrigationController, out_path: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))

    for term in controller.priority_score.terms:
        axes[0].plot(
            controller.priority_score.universe,
            controller.priority_score[term].mf,
            linewidth=2,
            label=term.capitalize(),
        )
    axes[0].axvline(PRIORITY_LOW_MAX, color="gray", linestyle="--", linewidth=1.0)
    axes[0].axvline(PRIORITY_MEDIUM_MAX, color="gray", linestyle="--", linewidth=1.0)
    axes[0].set_title("Output 1: Priority Score (0-100)")
    axes[0].set_xlabel("Priority Score")
    axes[0].set_ylabel("Membership Degree")
    axes[0].set_ylim(-0.05, 1.08)
    axes[0].grid(alpha=0.3)
    axes[0].legend()

    for term in controller.water_factor.terms:
        axes[1].plot(
            controller.water_factor.universe,
            controller.water_factor[term].mf,
            linewidth=2,
            label=term.capitalize(),
        )
    axes[1].set_title("Output 2: Water Allocation Factor (0-1)")
    axes[1].set_xlabel("Multiplier on Predicted Water Demand")
    axes[1].set_ylabel("Membership Degree")
    axes[1].set_ylim(-0.05, 1.08)
    axes[1].grid(alpha=0.3)
    axes[1].legend()

    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def plot_decision_surfaces(controller: FuzzyIrrigationController, out_path: Path) -> None:
    soils = np.linspace(0.0, 60.0, 61)
    demands = np.linspace(0.0, 15.0, 61)

    priority_grid = np.zeros((len(demands), len(soils)))
    water_grid = np.zeros((len(demands), len(soils)))

    for i, demand_mm in enumerate(demands):
        for j, soil_pct in enumerate(soils):
            _, p_score, w_factor = controller._compute_fuzzy_outputs(
                float(soil_pct), float(demand_mm)
            )
            priority_grid[i, j] = p_score
            water_grid[i, j] = w_factor

    fig, axes = plt.subplots(1, 2, figsize=(13, 5))

    im1 = axes[0].imshow(
        priority_grid,
        origin="lower",
        aspect="auto",
        extent=[soils[0], soils[-1], demands[0], demands[-1]],
        vmin=0,
        vmax=100,
        cmap="YlOrRd",
    )
    axes[0].axvline(DEFAULT_FIELD_CAPACITY_PCT, color="blue", linestyle="--", linewidth=1.2)
    axes[0].set_title("Priority Score Control Surface")
    axes[0].set_xlabel("Soil Moisture (%)")
    axes[0].set_ylabel("Demand (mm/day)")
    fig.colorbar(im1, ax=axes[0], label="Priority Score (0-100)")

    im2 = axes[1].imshow(
        water_grid,
        origin="lower",
        aspect="auto",
        extent=[soils[0], soils[-1], demands[0], demands[-1]],
        vmin=0,
        vmax=1,
        cmap="PuBu",
    )
    axes[1].axvline(DEFAULT_FIELD_CAPACITY_PCT, color="red", linestyle="--", linewidth=1.2)
    axes[1].set_title("Water Factor Control Surface")
    axes[1].set_xlabel("Soil Moisture (%)")
    axes[1].set_ylabel("Demand (mm/day)")
    fig.colorbar(im2, ax=axes[1], label="Water Factor (0-1)")

    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def main() -> None:
    controller = FuzzyIrrigationController()
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    print("=== Sample Decisions (20 m2 plots, varying soil moisture & demand) ===")
    samples = [
        (CropPlot("Z1", "Rice", 20.0, 10.0, 0.0, 32.0, 65.0), WaterPrediction("Z1", 180.0)),
        (CropPlot("Z2", "Corn", 20.0, 22.0, 0.0, 30.0, 70.0), WaterPrediction("Z2", 140.0)),
        (CropPlot("Z3", "Tomato", 20.0, 30.0, 0.0, 30.0, 70.0), WaterPrediction("Z3", 100.0)),
        (CropPlot("Z4", "Chilli", 20.0, 42.0, 8.0, 27.0, 82.0), WaterPrediction("Z4", 60.0)),
    ]
    print(
        f"{'Plot':<5} {'Crop':<7} {'Soil%':>6} {'Pred(L)':>8} {'mm/d':>6} "
        f"{'Score':>6} {'Level':<7} {'Factor':>7} {'Rec(L)':>8}"
    )
    for plot, pred in samples:
        info = controller.evaluate_with_details(plot, pred)
        dec = info["decision"]
        print(
            f"{dec.plot_id:<5} {plot.crop_type:<7} {plot.soil_moisture_pct:>6.1f} "
            f"{pred.predicted_water_l:>8.1f} {info['demand_mm']:>6.2f} "
            f"{dec.priority_score:>6.2f} {dec.priority_level:<7} "
            f"{info['water_factor']:>7.3f} {dec.recommended_water_l:>8.2f}"
        )

    print("\n=== Area-Scalability Check (soil=30%, demand=5.0 mm/day) ===")
    for scenario_id, cfg in SCENARIO_CONFIG.items():
        area = cfg["default_area_m2"]
        pred_l = area * 5.0
        plot = CropPlot(scenario_id, "Tomato", area, 30.0, 0.0, 30.0, 70.0)
        pred = WaterPrediction(scenario_id, pred_l)
        dec = controller.evaluate(plot, pred)
        print(
            f"{cfg['name']:<16}   area={area:>8.0f} m2   pred={pred_l:>8.1f} L   "
            f"score={dec.priority_score:>5.2f} ({dec.priority_level})   "
            f"rec={dec.recommended_water_l:>8.1f} L"
        )

    plot_input_mfs(controller, OUTPUT_DIR / "input_membership_functions.png")
    plot_output_mfs(controller, OUTPUT_DIR / "output_membership_functions.png")
    plot_decision_surfaces(controller, OUTPUT_DIR / "decision_surface_heatmaps.png")
    print(f"\nSaved charts to: {OUTPUT_DIR}")


if __name__ == "__main__":
    main()