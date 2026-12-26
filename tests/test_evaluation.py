"""Evaluation tests against the real simulator and trained artifacts."""
import csv
from dataclasses import replace
from math import fsum

import pytest

from modules.evaluation import (
    ExperimentConfig, OUTPUT_FILES, compare_pair, default_experiments,
    export_results, paired_comparisons, run_experiment, run_experiments,
)


@pytest.fixture(scope="module")
def results():
    """All six baseline pairs; load the trained NN only once."""
    return run_experiments()


def test_default_matrix():
    configs = default_experiments()
    assert len(configs) == 12
    assert len({c.experiment_id for c in configs}) == 12
    assert len({(c.scenario_id, c.water_supply_mode, c.irrigation_strategy)
                for c in configs}) == 12
    assert all(c.simulation_days == 7 for c in configs)
    assert all(len(c.crop_types) == 4 for c in configs)


@pytest.mark.parametrize("change", [
    {"rainfall_schedule": ()},
    {"rainfall_schedule": (-1,)},
    {"rainfall_schedule": (float("nan"),)},
    {"available_water_l": -1},
    {"total_area_m2": 0},
    {"initial_soil_moisture_pct": 101},
    {"humidity_pct": -1},
    {"crop_types": ("Invalid",)},
    {"irrigation_strategy": "invalid"},
    {"water_supply_mode": "invalid"},
])
def test_invalid_configuration(change):
    base = ExperimentConfig("X", "backyard", "daily", "conventional")
    with pytest.raises(ValueError):
        replace(base, **change)


def test_matrix_row_counts(results):
    assert len(results) == 12
    assert sum(len(r.daily_rows) for r in results) == 84
    assert sum(len(r.plot_rows) for r in results) == 336
    assert len(paired_comparisons(results)) == 6
    assert sum(r.summary["ga_days"] for r in results) == 42


@pytest.mark.parametrize("mode", ["daily", "finite"])
def test_water_budget(results, mode):
    for r in results:
        if r.config.water_supply_mode != mode:
            continue
        s = r.summary
        assert s["total_water_supplied_l"] == pytest.approx(
            s["water_budget_l"] * (7 if mode == "daily" else 1))
        assert s["total_allocated_water_l"] <= s["total_water_supplied_l"] + 1e-6
        assert s["total_allocated_water_l"] + s["cumulative_unused_water_l"] == pytest.approx(
            s["total_water_supplied_l"])
        for i, d in enumerate(r.daily_rows):
            assert 0 <= d["allocated_water_l"] <= d["available_water_l"] + 1e-6
            assert d["allocated_water_l"] + d["remaining_water_l"] == pytest.approx(d["available_water_l"])
            if mode == "finite" and i:
                assert d["available_water_l"] == pytest.approx(r.daily_rows[i-1]["remaining_water_l"])


def test_common_conditions_and_fresh_state(results):
    for pair in paired_comparisons(results):
        assert pair["initial_soil_moisture_pct"] == 30
    for result in results:
        first = [p for p in result.plot_rows if p["day"] == 1]
        assert all(p["soil_moisture_before_pct"] == 30 for p in first)
        assert len(first) == 4


def test_aggregation_and_water_balance(results):
    for r in results:
        s = r.summary
        assert s["total_allocated_water_l"] == pytest.approx(fsum(p["allocated_water_l"] for p in r.plot_rows))
        assert s["total_irrigation_loss_l"] == pytest.approx(fsum(
            p["irrigation_loss_mm"] * p["plot_area_m2"] for p in r.plot_rows))
        assert s["total_effective_irrigation_l"] + s["total_irrigation_loss_l"] == pytest.approx(s["total_allocated_water_l"])
        assert s["total_effective_rainfall_l"] + s["total_rainfall_loss_l"] == pytest.approx(
            s["total_rainfall_mm"] * s["total_area_m2"])
        assert s["total_evapotranspiration_l"] + s["total_unmet_evapotranspiration_l"] == pytest.approx(
            s["daily_et_target_mm"] * s["total_area_m2"] * s["simulation_days"])
        last = [p for p in r.plot_rows if p["day"] == 7]
        assert s["final_average_soil_moisture_pct"] == pytest.approx(
            fsum(p["soil_moisture_after_pct"] * p["plot_area_m2"] for p in last) / s["total_area_m2"])
        assert all(0 <= p["soil_moisture_after_pct"] <= 100 for p in r.plot_rows)


def test_ga_histories_and_na(results):
    for r in results:
        if r.config.irrigation_strategy == "conventional":
            assert r.summary["total_predicted_water_l"] is None
            assert not r.ga_rows
            assert all(d["ga_best_fitness"] is None for d in r.daily_rows)
            assert all(p["priority_score"] is None for p in r.plot_rows)
        else:
            assert r.summary["all_ga_constraints_satisfied"] is True
            assert {row["day"] for row in r.ga_rows} == set(range(1, 8))
            for daily in r.daily_rows:
                rows = [g for g in r.ga_rows if g["day"] == daily["day"]]
                assert [g["history_index"] for g in rows] == list(range(len(rows)))
                assert all(g["mean_fitness"] <= g["best_fitness"] + 1e-7 for g in rows)
                assert daily["ga_constraints_satisfied"] is True


def test_comparison_math(results):
    for row in paired_comparisons(results):
        c, h = row["conventional_water_used_l"], row["hybrid_water_used_l"]
        assert row["water_saved_l"] == pytest.approx(c-h)
        assert row["water_saving_pct"] == pytest.approx((c-h)/c*100)
        assert row["final_moisture_difference_pp"] == pytest.approx(
            row["hybrid_final_moisture_pct"] - row["conventional_final_moisture_pct"])


def test_unmatched_and_duplicate_pairs(results):
    with pytest.raises(ValueError):
        paired_comparisons(results[:1])
    with pytest.raises(ValueError):
        paired_comparisons([results[0], results[0], results[1]])
    with pytest.raises(ValueError):
        compare_pair(results[0], results[3])


def test_zero_budget():
    base = ExperimentConfig("ZERO-C", "backyard", "finite", "conventional",
                            rainfall_schedule=(0,), available_water_l=0)
    hybrid = replace(base, experiment_id="ZERO-H", irrigation_strategy="hybrid")
    c, h = run_experiments([base, hybrid])
    assert c.summary["water_supply_utilization_pct"] is None
    assert h.summary["total_allocated_water_l"] == 0
    assert compare_pair(c,h)["water_saving_pct"] is None


def test_zero_conventional_demand():
    r = run_experiment(ExperimentConfig("ZERO-D", "backyard", "daily", "conventional",
                                         rainfall_schedule=(0,), irrigation_depth_mm=0))
    assert r.summary["demand_coverage_pct"] == 100
    assert r.summary["zero_demand_days"] == 1
    assert r.summary["total_allocated_water_l"] == 0


def test_export(results, tmp_path):
    counts = export_results(results, tmp_path)
    assert set(counts) == set(OUTPUT_FILES)
    assert counts["experiment_summary.csv"] == 12
    assert counts["comparison_summary.csv"] == 6
    assert counts["daily_results.csv"] == 84
    assert counts["plot_results.csv"] == 336
    assert counts["ga_convergence.csv"] > 0
    for name, expected in counts.items():
        with (tmp_path/name).open(encoding="utf-8", newline="") as file:
            data = list(csv.DictReader(file))
        assert len(data) == expected
        assert all(None not in row for row in data)
    with pytest.raises(FileExistsError):
        export_results(results, tmp_path)
    assert export_results(results, tmp_path, overwrite=True) == counts
