"""Regression tests for high-noise selection and same-world regrasp."""

import unittest

import numpy as np

from physgrasp.sim import ObjectSpec
from strong_noise.recovery import attempt_recovery
from strong_noise.selector import StrongSelector, features, summarize


BOX = ObjectSpec("box", .04, .038, .055, .35, .42, contact_time=.022)


class StrongSelectorTest(unittest.TestCase):
    def model(self):
        x = features(BOX)
        return StrongSelector(np.array([5., 8., 12.]), np.array([x, x, x]), np.array(["box"]*3),
                              np.array([[0, 1, 0], [0, 1, 0], [1, 0, 1]]),
                              bandwidth=.14, joint_weight=1., shape_weight=1.,
                              width_bandwidth=None, margin=.01)

    def test_failure_changes_the_candidate_pool_and_excludes_the_failed_force(self):
        model = self.model()
        self.assertEqual(model.pick(BOX, .45, .48)[0], 8.)
        self.assertEqual(model.pick(BOX, .45, .48, failed_force=8.), (5., 1.))
        with self.assertRaisesRegex(ValueError, "on the selector ladder"):
            model.pick(BOX, .45, .48, failed_force=38.)

    def test_leave_one_object_out_and_roundtrip(self):
        model = self.model()
        weights = model.weights([features(BOX)], ["box"], .45, .48, exclude=np.array([0]))
        np.testing.assert_allclose(weights, [[0., .5, .5]])
        self.assertEqual(StrongSelector.restore(model.export()).pick(BOX, .45, .48),
                         model.pick(BOX, .45, .48))

    def test_summary_separates_initial_success_and_retry(self):
        rows = []
        for shape in ("box", "cylinder"):
            rows.append(dict(scenario=shape+"-000", method="strong_selector",
                             first_success=0, eventual_success=1, first_force_n=8., executed_retry=1))
            rows.append(dict(scenario=shape+"-000", method="fixed_12",
                             first_success=1, eventual_success=1, first_force_n=12., executed_retry=0))
        r = summarize(rows, dict(seed=1, bootstrap_samples=10))
        self.assertEqual(r["comparisons"]["fixed_12"]["first_success"]["delta"], -1.)
        self.assertEqual(r["comparisons"]["fixed_12"]["eventual_success"]["delta"], 0.)

    def test_recovery_reacquires_an_object_that_moved_in_the_same_world(self):
        # Archived soft-contact box-002 is a repeatable displaced-payload fixture.
        box = ObjectSpec("box", .03212732433762255, .04703028045309254, .0701536673447417,
                         .12712897893716, .21160931587538218,
                         dx=.00172818275180562, dy=.0031337387921161323, contact_time=.022)
        outcome = attempt_recovery(box, 12., 8.)
        self.assertEqual(outcome["first_success"], 0)
        self.assertEqual(outcome["second_success"], 1)
        self.assertEqual(outcome["status"], "regrasped")
        self.assertGreater(abs(outcome["settled_xyz_m"][1] - box.dy), .03)
        self.assertGreater(outcome["final_rise_m"], .10)

    def test_a_stalled_jaw_prevents_reapproach(self):
        outcome = attempt_recovery(BOX, 1.5, 12.)
        self.assertEqual(outcome["first_success"], 0)
        self.assertEqual(outcome["second_success"], 0)
        self.assertEqual(outcome["status"], "jaw_open_failed")

    def test_success_does_not_execute_a_second_attempt(self):
        outcome = attempt_recovery(BOX, 12., 8.)
        self.assertEqual(outcome["status"], "first_pass")
        self.assertIsNone(outcome["second_success"])
