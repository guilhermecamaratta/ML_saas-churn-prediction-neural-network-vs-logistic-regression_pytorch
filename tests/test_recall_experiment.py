"""Check daily alert budgets, threshold ties and sparse account histories."""
import unittest

import torch

from configuration import PLANS, USAGE_COLUMNS, WINDOW
from experiment_recall import engagement_signals, operating_policies, paired_change, queue_mask


class RecallExperimentTests(unittest.TestCase):
    def test_equal_scores_get_a_separate_queue_each_day(self):
        dates = torch.tensor([1, 2, 1, 2, 2, 2])
        accounts = torch.tensor([8, 5, 4, 9, 3, 7])
        alerts = queue_mask(torch.ones(6), dates, accounts, .5)
        self.assertEqual(alerts.tolist(), [False, True, True, False, True, False])

    def test_recall_cutoff_includes_all_tied_accounts(self):
        y = torch.tensor([1., 1., 0., 0., 1.])
        p = torch.tensor([.9, .6, .6, .6, .6])
        policies = operating_policies(y, p)
        self.assertTrue((p >= policies["target_recall"]).all())
        self.assertFalse(policies["any_validation_cutoff_meets_joint_goal"])
        self.assertIsNone(operating_policies(torch.tensor([1.] + [0.] * 20), torch.ones(21))["precision_floor"])

    def test_quiet_history_and_relative_changes(self):
        raw = torch.zeros(2, WINDOW, len(USAGE_COLUMNS))
        profile = torch.eye(len(PLANS))[:2]
        raw[1, -1, USAGE_COLUMNS.index("sessions")] = 2
        raw[1, -1, USAGE_COLUMNS.index("usage_minutes")] = 10
        x, names = engagement_signals(raw, profile, torch.tensor([3., 4.]))
        self.assertTrue(x.isfinite().all())
        self.assertEqual(x[:, names.index("minutes_per_session_halflife_7d")].tolist(), [0., 5.])
        self.assertAlmostEqual(float(x[0, names.index("essential_share_days_no_integrations_halflife_30d")]), 1.)
        self.assertEqual(float(x[1, names.index("essential_share_days_no_integrations_halflife_30d")]), 0.)

    def test_paired_recall_counts_only_actual_cancellations(self):
        y = torch.tensor([1., 1., 1., 0.])
        new = torch.tensor([True, False, True, False])
        old = torch.tensor([False, True, False, True])
        result = paired_change(y, torch.tensor([0, 1, 2, 0]), new, old)
        self.assertEqual((result["newly_caught"], result["no_longer_caught"], result["net_caught"]), (2, 1, 1))
        self.assertAlmostEqual(result["recall_difference"], 1 / 3)
