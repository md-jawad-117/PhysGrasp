"""Regression checks for releasing crossed pad contacts in MuJoCo."""

import unittest

import numpy as np

from jaw_release.evaluate import analyze
from jaw_release.retry import OPEN_MIN_M, clone_state, pads_by_side, retry, separate_pads, snapshot
from physgrasp.sim import ObjectSpec, make_model


FIXTURE = ObjectSpec("box", .04, .038, .055, .35, .42, contact_time=.022)


def compatible(model):
    typ, affinity = model.geom_contype, model.geom_conaffinity
    return ((typ[:, None] & affinity[None, :]) | (affinity[:, None] & typ[None, :])) != 0


class JawReleaseTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.first, cls.failed = snapshot(FIXTURE, 1.5)

    @classmethod
    def tearDownClass(cls):
        del cls.failed
        make_model.cache_clear()

    def test_releases_a_reproducible_legacy_jam_without_resetting_world(self):
        self.assertEqual(self.first["success"], 0)
        original_model, state = self.failed
        original_pads = original_model.geom_contype.copy()
        old = retry(self.failed, 12., fixed=False)
        improved = retry(self.failed, 12., fixed=True)
        self.assertEqual(old["status"], "jaw_open_failed")
        self.assertGreater(old["pad_contacts_at_check"], 0)
        self.assertGreater(improved["filter_steps"], 0)
        self.assertGreaterEqual(min(improved["released_jaw_positions_m"]), OPEN_MIN_M)
        self.assertEqual(improved["success"], 1)
        self.assertGreater(improved["final_rise_m"], .10)
        np.testing.assert_array_equal(original_model.geom_contype, original_pads)
        self.assertGreater(np.linalg.norm(state), 0.)

    def test_filter_preserves_external_compatibility_and_restores_masks(self):
        model, _ = clone_state(self.failed)
        sides = pads_by_side(model)
        both = sorted(sides[0] | sides[1])
        expected = compatible(model)
        original = expected.copy()
        expected[np.ix_(both, both)] = False
        explicit = model.pair_geom1.copy(), model.pair_geom2.copy()
        body = model.body_contype.copy(), model.body_conaffinity.copy()
        with self.assertRaisesRegex(RuntimeError, "forced"):
            with separate_pads(model, sides):
                np.testing.assert_array_equal(compatible(model), expected)
                np.testing.assert_array_equal(model.pair_geom1, explicit[0])
                np.testing.assert_array_equal(model.pair_geom2, explicit[1])
                raise RuntimeError("forced restoration check")
        np.testing.assert_array_equal(compatible(model), original)
        np.testing.assert_array_equal(model.body_contype, body[0])
        np.testing.assert_array_equal(model.body_conaffinity, body[1])

    def test_analysis_counts_openings_and_lift_success_separately(self):
        rows = [
            dict(scenario="box-0", first_success=0, legacy_eventual=0, fixed_eventual=1,
                 legacy_status="jaw_open_failed", fixed_status="regrasped", fixed_filter_steps=3),
            dict(scenario="cylinder-0", first_success=0, legacy_eventual=0, fixed_eventual=0,
                 legacy_status="jaw_open_failed", fixed_status="regrasp_failed", fixed_filter_steps=3),
        ]
        result = analyze(rows, dict(seed=9, bootstrap_samples=10))
        self.assertEqual(result["opened_fixed"], 2)
        self.assertEqual(result["fixed_successes"], 1)
        self.assertEqual(result["comparisons"]["first_only"]["delta"], .5)
