"""Check the pairing of fresh training seeds and held-out objects."""

import unittest

from validation.seed_panel import summarize


class SeedPanelTest(unittest.TestCase):
    def test_pairs_force_and_success_within_seed_and_object(self):
        rows = []
        for seed in (101, 102):
            for scenario in ("box-000", "cylinder-000"):
                rows.append(dict(condition="reference", method="data", seed=seed,
                                 scenario=scenario, success=1, force_n=12))
                rows.append(dict(condition="reference", method="physics", seed=seed,
                                 scenario=scenario, success=int(seed == 101), force_n=8))
        result, = summarize(list(reversed(rows)), [101, 102], ["box", "cylinder"], 2)
        self.assertEqual(result["delta"], [-0.5, -4.0])
        self.assertEqual(result["seeds_with_lower_force"], 2)
        self.assertEqual(result["seeds_with_lower_force_and_at_least_same_observed_success"], 1)
        self.assertEqual(result["crossed_bootstrap_ci"][1], [-4.0, -4.0])
