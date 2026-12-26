"""Regression checks for uncertainty-aware force selection."""

from dataclasses import replace
import unittest

import numpy as np

from physgrasp.sim import ObjectSpec
from selection.noise_aware import NoiseAwareSelector, load_ratio, summarize


BOX = ObjectSpec("box", .04, .04, .055, .5, .5)


class SelectorTest(unittest.TestCase):
    def make_selector(self):
        return NoiseAwareSelector(np.array([5., 12., 27.]), np.array([0., .6, .8]),
                                  np.array(["box"]*3), np.array([[1, 0, 0], [0, 1, 0], [0, 1, 0]]),
                                  bandwidth=.12, shape_weight=1., probability_margin=.01)

    def test_marginalizing_noise_can_change_the_action_without_raising_to_the_cap(self):
        model = self.make_selector()
        self.assertEqual(model.pick(BOX, 0., 0.)[0], 5.)
        chosen, score = model.pick(BOX, .6, .6)
        self.assertEqual(chosen, 12.)
        self.assertGreater(score, .5)

    def test_selection_tolerates_nonmonotone_success_curves(self):
        model = self.make_selector()
        np.testing.assert_array_equal(model.indices(np.array([[.96, .97, .20], [.40, .90, .85]])), [0, 1])

    def test_exclude_heldout_object_from_calibration_probabilities(self):
        model = self.make_selector()
        score = model.scores([0.], ["box"], .1, exclude=np.array([0]))
        np.testing.assert_array_equal(score, [[0., 1., 0.]])

    def test_validate_noise_and_inputs_and_roundtrip_model(self):
        model = self.make_selector()
        restored = NoiseAwareSelector.restore(model.export())
        self.assertEqual(model.pick(BOX, .30, .32), restored.pick(BOX, .30, .32))
        with self.assertRaisesRegex(ValueError, "nonnegative"):
            restored.pick(BOX, -.3, .32)
        with self.assertRaisesRegex(ValueError, "finite and positive"):
            load_ratio(replace(BOX, friction=0.))

    def test_summary_counts_objects_not_repeated_panel_policies(self):
        rows = []
        for scenario, success in (("box-0", 1), ("cylinder-0", 0)):
            for method, label in (("noise_aware", success), ("fixed_12", 0), ("bounded_stack", 0)):
                for _ in range(3 if method == "bounded_stack" else 1):
                    rows.append(dict(condition="soft_noisy", method=method, scenario=scenario,
                                     success=label, force_n=12.))
        result = summarize(rows, dict(seed=1, bootstrap_samples=100))["soft_noisy"]
        self.assertEqual(result["objects"], 2)
        self.assertEqual(result["methods"]["noise_aware"]["success"], .5)
        self.assertEqual(result["comparisons"]["bounded_stack"]["success_delta"], .5)
        self.assertEqual(result["comparisons"]["fixed_12"]["improved_objects"], 1)
