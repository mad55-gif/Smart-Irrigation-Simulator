"""Verify AI result projections; test doubles do not benchmark the real models."""
import unittest
from dataclasses import replace
from types import SimpleNamespace

from dashboard.ai_result_tables import (
    model_information, hybrid_run, prediction_rows, fuzzy_plot_rows,
    ga_daily_rows, ga_convergence_rows, ga_plot_rows,
)
from modules.simulation_service import SimulationConfig, run_simulation
from test_simulation_service import TestPipeline


class DashboardAITests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cfg = SimulationConfig(simulation_days=2, strategy="compare")
        cls.results = run_simulation(cfg, hybrid_pipeline=TestPipeline())
        run = hybrid_run(cls.results)
        ga = SimpleNamespace(best_fitness=.9, satisfaction_score=.8, utilization_score=1.,
            available_water_l=100., total_recommended_l=20., total_allocated_l=20.,
            generations_run=2, convergence_generation=2, execution_time_s=.1,
            constraints_satisfied=True, best_fitness_history=(.5,.8,.9),
            mean_fitness_history=(.3,.6,.8))
        cls.run_with_ga = {**run, "history": tuple(replace(day, ga_optimization=ga)
                                                   for day in run["history"])}

    def test_model_files(self):
        info = model_information()
        self.assertTrue(info["artifacts_present"])
        self.assertIn("R2", info["metrics"])

    def test_conventional_not_ai(self):
        self.assertIsNone(hybrid_run(self.results["strategies"]["conventional"]))

    def test_empty_session(self):
        self.assertIsNone(hybrid_run(None))
        self.assertEqual(prediction_rows(None), [])
        self.assertEqual(fuzzy_plot_rows(None), [])
        self.assertEqual(ga_daily_rows(None), [])

    def test_fuzzy_plot_rows(self):
        rows = fuzzy_plot_rows(hybrid_run(self.results))
        self.assertEqual(len(rows), 8)
        day_one = fuzzy_plot_rows(hybrid_run(self.results), 1)
        self.assertEqual(len(day_one), 4)
        self.assertTrue(all(r["Day"] == 1 for r in day_one))
        for row in rows:
            self.assertAlmostEqual(
                row["NN demand (mm/day)"] * row["Area (m²)"],
                row["NN predicted water (L)"],
            )
            self.assertAlmostEqual(
                row["Water factor"] * row["NN predicted water (L)"],
                row["Fuzzy recommended water (L)"],
            )

    def test_prediction_conversion(self):
        rows = prediction_rows(hybrid_run(self.results))
        self.assertEqual(len(rows), 8)
        for row in rows:
            self.assertAlmostEqual(row["Predicted irrigation (mm/day)"] * row["Area (m²)"],
                                   row["NN predicted water (L)"])

    def test_missing_telemetry(self):
        self.assertEqual(ga_daily_rows(hybrid_run(self.results)), [])

    def test_telemetry_per_day(self):
        rows = ga_daily_rows(self.run_with_ga)
        self.assertEqual(len(rows), 2)
        self.assertEqual(rows[0]["Best fitness"], .9)
        self.assertTrue(rows[0]["Constraints satisfied"])

    def test_convergence_day_filter(self):
        rows = ga_convergence_rows(self.run_with_ga, 2)
        self.assertEqual(len(rows), 3)
        self.assertEqual([r["History index"] for r in rows], [0,1,2])
        self.assertTrue(all(r["Day"] == 2 for r in rows))

    def test_plot_allocation(self):
        rows = ga_plot_rows(self.run_with_ga, 1)
        self.assertEqual(len(rows), 4)
        self.assertAlmostEqual(sum(r["Allocated water (L)"] for r in rows),
                               self.run_with_ga["history"][0].allocated_water_l)

    def test_single_convergence_record(self):
        day = self.run_with_ga["history"][0]
        ga = SimpleNamespace(best_fitness_history=(1.,), mean_fitness_history=(1.,))
        rows = ga_convergence_rows({"history": [replace(day, ga_optimization=ga)]})
        self.assertTrue(rows[0]["Single-record history"])


if __name__ == "__main__":
    unittest.main()
