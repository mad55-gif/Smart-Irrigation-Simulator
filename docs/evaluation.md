# Phase 9 — Experimental evaluation

## Purpose

Evaluate the integrated Neural Network → Fuzzy Logic → Genetic Algorithm
pipeline against the conventional fixed-depth proportional allocation strategy.
The experiment engine uses the existing multi-day simulator and its telemetry,
without changing its models, crop rules or soil water balance.

## Run

From the project root with the existing Python virtual environment activated:

```powershell
python -m pytest tests/test_evaluation.py -v
python -m scripts.run_experiments
python -m pytest -q
```

The command writes five CSV files to `results/` by default. If those files
already exist, it exits before running simulations. Choose a different
directory with `--output-dir results/repeat_01` or deliberately replace the
five CSVs by adding `--overwrite`. Unrelated files are not deleted.

## Experiment design

All runs use seven days, Rice/Corn/Tomato/Chilli in equal-area zones, initial
soil moisture 30%, temperature 30 °C, humidity 70%, ET target 4 mm/day,
and rainfall [0, 0, 5, 0, 10, 0, 0] mm. Conventional irrigation requests
5 mm/day, subject to the supply budget; hybrid irrigation uses the saved
NN, fuzzy controller and GA defaults (seed 42). Soil-water-balance defaults
are 300 mm root depth, 40% field capacity, 90% irrigation efficiency and
80% rainfall efficiency. The values are existing prototype assumptions,
not measured farm parameters. Each run starts with a fresh environment.

| Experiment IDs (conventional / hybrid) | Scenario | Area (m²) | Supply mode | Budget (L) | Total supply over 7 days (L) |
|---|---|---:|---|---:|---:|
| EXP01 / EXP02 | Backyard | 20 | Daily | 100/day | 700 |
| EXP03 / EXP04 | Backyard | 20 | Finite | 100 total | 100 |
| EXP05 / EXP06 | Medium | 500 | Daily | 2,000/day | 14,000 |
| EXP07 / EXP08 | Medium | 500 | Finite | 2,000 total | 2,000 |
| EXP09 / EXP10 | Large | 10,000 | Daily | 40,000/day | 280,000 |
| EXP11 / EXP12 | Large | 10,000 | Finite | 40,000 total | 40,000 |

Daily mode resets the budget, while finite mode carries the remaining water
forward. Compare strategies *within* each pair. Daily and finite modes do
not receive equal seven-day volumes; they model different supply conditions.
Medium and large have the same litres per m², so similar normalized
performance is expected. GA is run with a fixed seed; this evaluation is not
a multi-seed statistical comparison or a sensitivity analysis.

## Outputs

| File | Data rows in default matrix | Use |
|---|---:|---|
| experiment_summary.csv | 12 | Overall KPIs per run |
| comparison_summary.csv | 6 | Matched strategy comparisons |
| daily_results.csv | 84 | Daily demand, supply, use, moisture, water balance and GA metrics |
| plot_results.csv | 336 | Per-crop results (four zones per day) |
| ga_convergence.csv | Variable | Actual best/mean fitness history for every hybrid day |

Join tables using experiment_id; daily and plot data also use day;
plot data use plot_id, and GA history uses history_index. There are 42
hybrid days with GA telemetry. The exact convergence row count depends on
the recorded history. Index 0 is the first recorded state; a one-record
history can be returned by a shortcut (e.g. zero water), not an observed
multi-generation optimization curve. generations_run and
convergence_generation are the original module's reported values.
GA execution time varies by machine.

Blank CSV values mean not applicable or undefined (e.g. no GA in the
conventional strategy, or a ratio with zero denominator). Conventional
required_water_l is the fixed-depth baseline demand; hybrid required_water_l
is the fuzzy recommendation, not NN predicted demand. GA satisfaction
and utilization scores are GA objective components, not agronomic measures.

## Metrics

- Water saved (L) = conventional allocation − hybrid allocation.
- Water saving (%) = 100 × water saved / conventional allocation
  (undefined when conventional allocation is zero).
- Strategy demand coverage (%) = 100 × allocated / strategy demand;
  100% by convention when demand is zero, with zero_demand_days reported.
- Supply utilization (%) = 100 × total allocated / total supplied
  (undefined when supply is zero).
- Cumulative unused water = total supplied − total allocated; in daily
  mode this is *not* the balance of a stored reservoir. last_day_remaining_water_l
  reports the last day's actual simulator balance.
- Final moisture difference (percentage points) = hybrid final area-weighted
  average moisture − conventional final area-weighted average moisture.
- Mean/min/max/std of daily moisture use the end-of-day area-weighted farm
  averages, with population standard deviation. Minimum plot-day moisture
  separately identifies the lowest individual end-of-day plot moisture.
- Water-balance depths (mm) are converted to litres using each plot's area
  (1 mm over 1 m² = 1 L), then summed over plots and days.
  Evapotranspiration is actual modeled ET; unmet ET is target minus actual.
- Drainage, effective irrigation/rainfall and irrigation/rainfall losses
  use the simulator's values directly.

## Interpretation

Compare savings, allocation shortages, soil moisture, unmet ET and drainage
together. The conventional and hybrid strategies have different demand
definitions, so 100% demand coverage does not establish equal crop-water
satisfaction. Lower irrigation use or zero modeled unmet ET does not prove
higher crop yield, adequate soil moisture for each crop, or real-world
water-use efficiency. The baseline is a simple fixed-depth policy rather than
a calibrated conventional irrigation controller. Rainfall and climate are
controlled inputs, and the soil model and crop demand model are simplified.
Physical validation, crop-specific stress thresholds, additional weather
profiles and independent GA seeds would be needed for stronger claims.

## Report figures / dashboard integration

Use the actual generated CSVs (not hardcoded example numbers):

1. Grouped bar chart: total allocated litres by strategy for each matched
   scenario and supply mode (separate plots/scales for very different areas).
2. Grouped bar chart: water saving percentage by matched scenario/mode.
3. Line chart: daily average soil moisture, both strategies.
4. Per-plot grouped bar chart: NN prediction, fuzzy recommendation, and GA
   allocation for a selected hybrid experiment/day.
5. Line chart: GA best and mean fitness for a selected hybrid day; label
   single-record histories as shortcuts rather than convergence curves.
6. Table of demand coverage, final moisture change, unmet ET and drainage.

The dashboard can call `run_experiment(ExperimentConfig(...))` for a custom
case, or read the CSVs for precomputed baseline comparisons. Do not hardcode
baseline CSV values as live interactive simulation results.

## Tests and reproducibility

`tests/test_evaluation.py` validates matrix size, input rejection, water
budgets, independent initial state, aggregate water balance, GA histories,
pairing, undefined ratios, and CSV export. Existing model and preprocessing
artifacts must be present in models/. No extra dependencies are introduced.
Save the actual test log and CSVs from your own Windows run as report evidence.
Record the Git commit and environment when publishing results.
