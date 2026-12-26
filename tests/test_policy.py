"""Policy tuning and predictive score regression tests."""

import unittest
import numpy as np

from physgrasp.evaluate import score_predictions
from physgrasp.learn import choose, first_or_max


class PolicyTest(unittest.TestCase):
    def test_first_eligible_on_a_nonmonotone_ladder(self):
        rows = [[False, True, False, True], [False, False, False, False]]
        np.testing.assert_array_equal(first_or_max(np.array(rows)), [1, 3])

    def test_tuning_tracks_an_unmet_target(self):
        forces = np.array([2., 4., 9.])
        labels = np.array([[0, 1, 1], [0, 0, 0], [0, 1, 1]])
        choices = np.broadcast_to(np.arange(len(forces))[:, None], (3, 3))
        once = choose("fixed", forces, choices, labels, forces, 0.9,
                      fraction=None, seed=None)
        self.assertFalse(once.target_met)
        self.assertEqual(once.parameter, 4)

    def test_auc_counts_ties_and_brier_uses_probabilities(self):
        scores = score_predictions([0, 1, 0, 1], [0.25, 0.25, 0.75, 0.75])
        self.assertEqual(scores["auc"], 0.5)
        self.assertEqual(scores["brier"], 0.3125)
