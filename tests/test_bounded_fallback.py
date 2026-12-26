"""Tests for bounded fallback selection and its comparison protocol."""

from dataclasses import replace
import unittest

import numpy as np

from deployment.fallback import BoundedFallback, fit_fallback, report, select_force
from physgrasp.sim import ObjectSpec


FORCES = np.array([1.5, 3., 5., 8., 12., 18., 27., 38.])
BOX = ObjectSpec("box", .04, .04, .055, .5, .5)


class Command:
    def __init__(self, force, abstained):
        self.command = force, abstained

    def pick(self, spec, ladder):
        return self.command


class FallbackTest(unittest.TestCase):
    def test_abstention_uses_rounded_load_and_obeys_both_limits(self):
        rule = BoundedFallback(1.25, 3., 27.)
        self.assertEqual(select_force(Command(38, True), BOX, FORCES, rule), (8., True))
        self.assertEqual(rule.pick(replace(BOX, mass=.01), FORCES), 3.)
        self.assertEqual(rule.pick(replace(BOX, friction=.01), FORCES), 27.)
        with self.assertRaisesRegex(ValueError, "below the maximum"):
            BoundedFallback(1.25, 3., 38.).pick(BOX, FORCES)
        with self.assertRaisesRegex(ValueError, "finite and positive"):
            rule.pick(replace(BOX, friction=0.), FORCES)

    def test_only_abstention_modifies_the_command(self):
        fallback = BoundedFallback(1.25, 3., 27.)
        for force in (1.5, 12., 38.):
            self.assertEqual(select_force(Command(force, False), BOX, FORCES, fallback),
                             (force, False))

    def test_calibration_protects_nominal_success_before_maximizing_soft_success(self):
        ladder = np.array([3., 8., 18., 38.])
        cases = [("a", BOX), ("b", BOX)]
        labels = {}
        for stage in ("reference", "contact"):
            for name, _ in cases:
                for force in ladder:
                    labels[stage, name, force] = int(force in (
                        (8., 38.) if stage == "reference" else (8., 18.) if name == "a" else (18.,)))
        fitted = fit_fallback(cases, labels, ladder, tolerance=.02)
        self.assertEqual(fitted["rule"]["cap_n"], 8.)
        self.assertEqual(fitted["nominal_success"], 1.)
        self.assertEqual(fitted["soft_success"], .5)

    def test_report_keeps_deliberate_maximum_separate_from_rescue(self):
        rows = [
            dict(condition="contact", scenario="a", fallback=1, legacy_force_n=38,
                 bounded_force_n=8, legacy_success=0, bounded_success=1),
            dict(condition="contact", scenario="a", fallback=0, legacy_force_n=38,
                 bounded_force_n=38, legacy_success=1, bounded_success=1),
            dict(condition="contact", scenario="b", fallback=0, legacy_force_n=8,
                 bounded_force_n=8, legacy_success=0, bounded_success=0),
        ]
        result, = report(rows, dict(seed=100, bootstrap_samples=200, max_force_n=38))
        self.assertEqual(result["rescues"], 1)
        self.assertEqual(result["fallback_cases"]["delta"], 1.)
        self.assertEqual(result["all_cases"]["delta"], .25)
        self.assertEqual(result["deliberate_max"], 1)
