"""Verify cohort timing and the fixed-capacity evaluation in the source study."""
import unittest

import numpy as np

from experiment_source_study import curve, queue
from source_study_simulator import GROUPS, simulate


class SourceStudyTests(unittest.TestCase):
    def test_extending_the_simulation_preserves_snapshots_and_labels(self):
        short = simulate(accounts=150, periods=9, seed=2)
        x, accounts, months, labels = simulate(accounts=150, periods=12, seed=2)
        keep = months <= short[2].max()
        for old, extended in zip(short, (x, accounts, months, labels)):
            np.testing.assert_array_equal(old, extended[keep])
        self.assertEqual(x.shape[1:], (12, sum(map(len, GROUPS.values()))))
        self.assertTrue(np.isfinite(x).all())
        # A positive at the previous snapshot implies the account has exited by this one.
        for month in np.unique(months)[1:]:
            exited = accounts[(months == month-1) & (labels == 1)]
            self.assertFalse(np.isin(exited, accounts[months == month]).any())

    def test_equal_scores_break_ties_by_account_within_each_date(self):
        accounts = np.tile(np.arange(1001)[::-1], 2)
        days = np.repeat([0, 1], 1001)
        meta = np.column_stack((accounts, days, np.zeros_like(days)))
        np.testing.assert_array_equal(queue(np.ones(2002), meta), accounts < 1000)

    def test_equal_scores_form_one_pr_point(self):
        p, r = curve(np.array([1, 0, 1]), np.ones(3))
        np.testing.assert_allclose(p, [2/3])
        np.testing.assert_array_equal(r, [1.])
