"""Controller and label sanity checks for real MuJoCo trials."""

import unittest

from physgrasp.sim import ObjectSpec, run_trial


class GraspTest(unittest.TestCase):
    def test_box_force_and_contact_labels(self):
        box = ObjectSpec("box", 0.04, 0.038, 0.055, 0.35, 0.42)
        weak = run_trial(box, 1)
        strong = run_trial(box, 18)
        self.assertEqual(weak["success"], 0)
        self.assertEqual(weak["floor_hold_fraction"], 1)
        self.assertEqual(strong["success"], 1)
        self.assertGreater(strong["min_hold_rise_m"], 0.10)
        self.assertEqual(strong["bilateral_hold_fraction"], 1)
        self.assertEqual(strong["floor_hold_fraction"], 0)
        self.assertAlmostEqual(strong["left_normal_n"], 18, delta=3)
        self.assertAlmostEqual(strong["right_normal_n"], 18, delta=3)
        self.assertEqual(strong, run_trial(box, 18))

    def test_low_friction_requires_more_force(self):
        low = ObjectSpec("box", 0.04, 0.038, 0.055, 0.35, 0.16)
        high = ObjectSpec("box", 0.04, 0.038, 0.055, 0.35, 0.75)
        self.assertEqual(run_trial(low, 8)["success"], 0)
        self.assertEqual(run_trial(high, 8)["success"], 1)
