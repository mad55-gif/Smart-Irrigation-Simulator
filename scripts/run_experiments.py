"""Execute the standard 12-experiment comparison and save CSV evidence."""
import argparse
from pathlib import Path

from modules.evaluation import (
    OUTPUT_FILES, default_experiments, export_results,
    paired_comparisons, run_experiments,
)

ROOT = Path(__file__).resolve().parent.parent


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=ROOT / "results")
    parser.add_argument("--overwrite", action="store_true",
                        help="Replace existing evaluation CSVs.")
    args = parser.parse_args()
    if not args.overwrite and any((args.output_dir / f).exists() for f in OUTPUT_FILES):
        parser.error("Results already exist. Choose --output-dir or explicitly use --overwrite.")
    configs = default_experiments()
    print("=" * 88)
    print("SMART IRRIGATION SIMULATOR - PAIRED EVALUATION")
    print(f"Experiments: {len(configs)} | Days per experiment: {configs[0].simulation_days}")
    print("=" * 88)
    results = run_experiments(configs, progress=lambda c: print(
        f"Running {c.experiment_id}: {c.scenario_id} / {c.water_supply_mode} / "
        f"{c.irrigation_strategy}", flush=True))
    print("\nPAIRED RESULTS (litres; moisture difference in percentage points)")
    print(f"{'Scenario':<13} {'Supply':<8} {'Conventional':>14} {'Hybrid':>14} "
          f"{'Saved %':>10} {'Moisture diff':>15}")
    for row in paired_comparisons(results):
        pct = row["water_saving_pct"]
        label = f"{pct:.2f}" if pct is not None else "N/A"
        print(f"{row['scenario_id']:<13} {row['water_supply_mode']:<8} "
              f"{row['conventional_water_used_l']:>14.2f} "
              f"{row['hybrid_water_used_l']:>14.2f} {label:>10} "
              f"{row['final_moisture_difference_pp']:>15.2f}")
    counts = export_results(results, args.output_dir, overwrite=args.overwrite)
    print("\nEXPORTED RESULTS")
    for filename, count in counts.items():
        print(f"{filename}: {count} data rows")
    print(f"Output: {args.output_dir.resolve()}")
    print("Coverage uses each strategy's own demand. Check soil moisture and unmet ET too.")
    print("Evaluation status: SUCCESS")


if __name__ == "__main__":
    main()
