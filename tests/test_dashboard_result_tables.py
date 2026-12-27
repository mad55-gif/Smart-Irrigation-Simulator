"""Test display projections without a dependency on Streamlit."""
import unittest
from dataclasses import replace

from dashboard.result_tables import available_runs, daily_rows, plot_rows, summary_rows
from modules.simulation_service import SimulationConfig, run_simulation
from test_simulation_service import TestPipeline


class DashboardResultTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.cfg = SimulationConfig(simulation_days=3, strategy="compare")
        cls.result = run_simulation(cls.cfg, hybrid_pipeline=TestPipeline())
        cls.runs = available_runs(cls.result)

    def test_empty_session(self):
        self.assertEqual(available_runs(None), {})

    def test_paired_daily_and_plot_rows(self):
        days = daily_rows(self.runs)
        plots = plot_rows(self.runs)
        self.assertEqual(len(days), 6)
        self.assertEqual(len(plots), 24)
        self.assertEqual({r["Strategy"] for r in days}, {"Conventional", "Hybrid AI"})

    def test_legacy_single_run(self):
        c = self.runs["conventional"]
        self.assertEqual(set(available_runs(c)), {"conventional"})

    def test_conventional_nn_values_not_applicable(self):
        rows = plot_rows({"conventional": self.runs["conventional"]})
        self.assertTrue(all(r["NN predicted water (L)"] is None for r in rows))

    def test_hybrid_nn_values_present(self):
        rows = daily_rows({"hybrid": self.runs["hybrid"]})
        self.assertTrue(all(r["NN predicted water (L)"] > 0 for r in rows))

    def test_summary_allocation_and_unused_water(self):
        for row, strategy in zip(summary_rows(self.runs), self.runs):
            summary = self.runs[strategy]["summary"]
            self.assertAlmostEqual(row["Allocated water (L)"], summary["total_allocated_water_l"])
            self.assertAlmostEqual(row["Unused water across run (L)"],
                                   summary["total_water_supplied_l"] - summary["total_allocated_water_l"])

    def test_et_and_drainage_volume_consistent(self):
        rows = plot_rows(self.runs)
        for summary in summary_rows(self.runs):
            for field in ("Unmet ET (L)", "Drainage (L)"):
                self.assertAlmostEqual(summary[field], sum(r[field] for r in rows
                                       if r["Strategy"] == summary["Strategy"]))

    def test_daily_mode_last_day_distinct_from_total(self):
        summary = summary_rows({"hybrid": self.runs["hybrid"]})[0]
        self.assertGreater(summary["Unused water across run (L)"], summary["Last-day remaining water (L)"])

    def test_finite_budget_remaining(self):
        run = run_simulation(replace(self.cfg, strategy="conventional",
                                     water_supply_mode="finite", available_water_l=1000))
        summary = summary_rows(available_runs(run))[0]
        self.assertAlmostEqual(summary["Unused water across run (L)"], summary["Last-day remaining water (L)"])


if __name__ == "__main__":
    unittest.main()
