"""Service contract tests (also runnable without pytest through unittest)."""
from dataclasses import replace
from types import SimpleNamespace
import unittest

from modules.contracts import IrrigationDecision, WaterAllocation, WaterPrediction
from modules.simulation_service import SimulationConfig, get_scenario_options, run_simulation


class TestPipeline:
    """Deterministic test double; not an AI model or performance benchmark."""
    def run(self, plots, available_water):
        predictions = tuple(WaterPrediction(p.plot_id, 2 * p.plot_area_m2) for p in plots)
        decisions = tuple(IrrigationDecision(p.plot_id, 50.0, "Medium", p.plot_area_m2) for p in plots)
        demand = sum(d.recommended_water_l for d in decisions)
        ratio = min(1.0, available_water / demand) if demand else 0.0
        allocations = tuple(WaterAllocation(d.plot_id, d.recommended_water_l * ratio) for d in decisions)
        return SimpleNamespace(predictions=predictions, decisions=decisions,
                               allocations=allocations, ga_optimization=None)


class SimulationServiceTests(unittest.TestCase):
    def setUp(self):
        self.config = SimulationConfig(simulation_days=2, strategy="conventional")

    def test_presets(self):
        options = get_scenario_options()
        self.assertEqual(set(options), {"backyard", "medium", "large"})
        self.assertEqual(options["backyard"]["default_area_m2"], 20)
        self.assertEqual(options["medium"]["default_water_l"], 2000)
        self.assertEqual(options["large"]["default_area_m2"], 10000)

    def test_conventional_legacy_keys(self):
        result = run_simulation(self.config)
        self.assertEqual(result["primary_strategy"], "conventional")
        self.assertEqual(len(result["history"]), 2)
        self.assertEqual(result["summary"]["completed_days"], 2)
        self.assertEqual(result["scenario_summary"]["number_of_zones"], 4)
        self.assertIsNone(result["comparison"])

    def test_finite_water_budget(self):
        result = run_simulation(replace(self.config, water_supply_mode="finite", available_water_l=30))
        self.assertLessEqual(result["summary"]["total_allocated_water_l"], 30)

    def test_custom_area_and_crops(self):
        result = run_simulation(replace(self.config, total_area_m2=60, crop_types=("Corn", "Rice")))
        self.assertEqual(len(result["history"][0].plot_results), 2)
        self.assertAlmostEqual(result["history"][0].plot_results[0].plot_area_m2, 30)

    def test_compare_fresh_state(self):
        result = run_simulation(replace(self.config, strategy="compare", water_supply_mode="finite"),
                                hybrid_pipeline=TestPipeline())
        c, h = (result["strategies"][name] for name in ("conventional", "hybrid"))
        self.assertEqual(result["primary_strategy"], "hybrid")
        self.assertEqual(c["history"][0].available_water_l, h["history"][0].available_water_l)
        self.assertEqual(c["history"][0].plot_results[0].soil_moisture_before_pct,
                         h["history"][0].plot_results[0].soil_moisture_before_pct)
        self.assertAlmostEqual(result["comparison"]["water_saved_l"],
                               c["summary"]["total_allocated_water_l"] - h["summary"]["total_allocated_water_l"])

    def test_zero_budget(self):
        result = run_simulation(replace(self.config, strategy="compare", available_water_l=0),
                                hybrid_pipeline=TestPipeline())
        self.assertEqual(result["comparison"]["water_saved_l"], 0)
        self.assertIsNone(result["comparison"]["water_saving_pct"])

    def test_hybrid_only(self):
        result = run_simulation(replace(self.config, strategy="hybrid"), hybrid_pipeline=TestPipeline())
        self.assertEqual(set(result["strategies"]), {"hybrid"})
        self.assertGreater(result["summary"]["total_predicted_water_l"], 0)

    def test_invalid_inputs(self):
        for kwargs in ({"simulation_days": 0}, {"simulation_days": 366},
                       {"strategy": "invalid"}, {"crop_types": ()},
                       {"crop_types": ("Rice", "Rice")}, {"rainfall_mm": -1},
                       {"humidity_pct": 101}, {"total_area_m2": 0},
                       {"scenario_id": "unknown"}):
            with self.subTest(kwargs=kwargs):
                with self.assertRaises(ValueError):
                    replace(self.config, **kwargs)


if __name__ == "__main__":
    unittest.main()
