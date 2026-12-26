"""Checks for the held-out robustness protocol."""

import unittest

import numpy as np

from physgrasp.sim import ObjectSpec
from validation.replicate import conditions, ladder_fields, lower_bound, new_cases


CONFIG = dict(seed=724199, shapes=["box", "cylinder"], objects_per_shape=3,
              mass_log_noise=0.30, friction_log_noise=0.32, gravity_scale=1.25,
              contact_time=0.022, offset_m=0.009)


class ReplicationTest(unittest.TestCase):
    def test_observation_noise_does_not_change_the_simulated_object(self):
        original = ObjectSpec("box", .04, .04, .05, .5, .4, dy=.001)
        rows = {name: (stage, physical, observed) for name, stage, physical, observed
                in conditions(CONFIG, original, np.random.default_rng(27))}
        for name in ("mass_noise", "friction_noise", "both_noise"):
            stage, physical, observed = rows[name]
            self.assertEqual(stage, "reference")
            self.assertEqual(physical, original)
            self.assertNotEqual(physical, observed)
        self.assertEqual(rows["mass_noise"][2].friction, original.friction)
        self.assertEqual(rows["friction_noise"][2].mass, original.mass)
        self.assertEqual(rows["both_noise"][2].mass, rows["mass_noise"][2].mass)
        self.assertEqual(rows["both_noise"][2].friction, rows["friction_noise"][2].friction)
        for name in ("gravity", "contact", "gravity_contact", "offset"):
            self.assertEqual(rows[name][2], original)
        self.assertEqual(rows["gravity"][1].contact_time, original.contact_time)
        self.assertEqual(rows["contact"][1].gravity_scale, original.gravity_scale)
        self.assertEqual(abs(rows["offset"][1].dy), CONFIG["offset_m"])

    def test_replication_samples_are_balanced_and_repeatable(self):
        objects = list(new_cases(CONFIG))
        self.assertEqual(objects, list(new_cases(CONFIG)))
        self.assertEqual([o.shape for _, o in objects], ["box"] * 3 + ["cylinder"] * 3)
        self.assertEqual(len({name for name, _ in objects}), 6)
        self.assertNotEqual(objects, list(new_cases(CONFIG | {"seed": CONFIG["seed"] + 1})))

    def test_max_force_can_fail_when_a_lower_command_succeeds(self):
        stats = ladder_fields([2., 10., 20., 38.], [0, 1, 1, 0])
        self.assertEqual(stats, dict(any_success=1, min_success_force_n=10.,
                                     max_force_success=0, nonmonotone=1))
        self.assertIsNone(ladder_fields([2., 38.], [0, 0])["min_success_force_n"])

    def test_confidence_gate_accounts_for_case_count(self):
        self.assertGreater(lower_bound(24, 24), .85)
        self.assertLess(lower_bound(23, 24), .85)
        self.assertEqual(lower_bound(0, 24), 0.)


if __name__ == "__main__":
    unittest.main()
