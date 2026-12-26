"""Check repeated log-scale measurement fusion."""

import unittest

from physgrasp.sim import ObjectSpec
from strong_noise.repeated_readings import fuse


class RepeatedReadingsTest(unittest.TestCase):
    def setUp(self):
        self.first = ObjectSpec("box", .04, .038, .055, .25, .36)
        self.second = ObjectSpec("box", .04, .038, .055, 1., 1.)

    def test_independent_logs_are_averaged_geometrically(self):
        combined, mass_sd, friction_sd = fuse(self.first, self.second, 0.)
        self.assertAlmostEqual(combined.mass, .50)
        self.assertAlmostEqual(combined.friction, .60)
        self.assertAlmostEqual(mass_sd, .45 / 2**.5)
        self.assertAlmostEqual(friction_sd, .48 / 2**.5)

    def test_correlated_measurements_carry_more_uncertainty(self):
        _, mass_sd, friction_sd = fuse(self.first, self.second, .5)
        self.assertAlmostEqual(mass_sd, .45 * .75**.5)
        self.assertAlmostEqual(friction_sd, .48 * .75**.5)
        self.assertAlmostEqual(fuse(self.first, self.first, 1.)[1], .45)
        with self.assertRaises(ValueError):
            fuse(self.first, self.second, 1.5)
