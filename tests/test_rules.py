"""Check metric edge cases, temporal boundaries and gradient flow."""

import sys
import unittest
from pathlib import Path
from unittest import mock

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import data
from evaluation import (metrics, calibrate, fit_calibration, select_threshold,
                        recall_at_volume, bootstrap_ap_difference)
from data import summarize_window, summary_names, ChurnWindows
from models import create_model, describe_model


class ExperimentRules(unittest.TestCase):
    def test_perfect_prediction(self):
        result = metrics(torch.tensor([0, 1, 0, 1]), torch.tensor([0.1, 0.9, 0.2, 0.8]))
        self.assertAlmostEqual(result["pr_auc_ap"], 1.)
        self.assertAlmostEqual(result["roc_auc"], 1.)

    def test_tied_scores(self):
        result = metrics(torch.tensor([1, 0, 1, 0]), torch.full((4,), 0.5))
        self.assertAlmostEqual(result["pr_auc_ap"], 0.5)
        self.assertAlmostEqual(result["roc_auc"], 0.5)

    def test_reversed_ranking(self):
        result = metrics(torch.tensor([0, 0, 1, 1]), torch.tensor([0.9, 0.8, 0.2, 0.1]))
        self.assertAlmostEqual(result["roc_auc"], 0.)
        self.assertEqual(result["confusion_matrix"]["false_negative"], 2)

    def test_future_usage_cannot_change_features(self):
        history = torch.rand(2, 120, 11)
        profile = torch.rand(2, 9)
        tenures = torch.tensor([10, 20])
        accounts = torch.arange(2)
        before = summarize_window(history, profile, tenures, accounts, 89)
        history[:, 90:] = 10000
        after = summarize_window(history, profile, tenures, accounts, 89)
        torch.testing.assert_close(before, after)
        self.assertEqual(before.shape[1], len(summary_names()))
        self.assertEqual(before.shape[1], 58)

    def test_window_ends_at_reference_date(self):
        history = torch.arange(120).float()[None, :, None].expand(1, 120, 11)
        base = {"history": history, "examples": torch.tensor([[0, 99, 1]]),
                "summaries": torch.zeros(1, 58), "sequence_mean": torch.zeros(11), "sequence_std": torch.ones(11)}
        sequence, _, y = ChurnWindows(base, torch.tensor([0])).__getitems__([0])
        self.assertEqual(float(sequence[0, 0, 0]), 10.)
        self.assertEqual(float(sequence[0, -1, 0]), 99.)
        self.assertEqual(float(y[0]), 1.)

    def test_both_models_receive_gradients(self):
        for name in ("logistic", "gru"):
            model = create_model(name, 58, 11, hidden_size=16, layers=1)
            logits = model(torch.rand(4, 90, 11), torch.rand(4, 58))
            loss = torch.nn.functional.binary_cross_entropy_with_logits(logits, torch.tensor([0., 1., 0., 1.]))
            loss.backward()
            self.assertTrue(all(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters()))

    def test_calibration_preserves_order(self):
        p = calibrate(torch.tensor([-2., 0., 2.]), {"scale": 1.7, "bias": -0.8})
        self.assertTrue((p[1:] > p[:-1]).all())

    def test_calibration_accepts_inference_tensors(self):
        with torch.inference_mode():
            logits = torch.tensor([-2., 0., 1., 3.])
            y = torch.tensor([0., 0., 1., 1.])
        calibration_fit = fit_calibration(logits, y)
        self.assertGreater(calibration_fit["scale"], 0)
        self.assertTrue(torch.isfinite(calibrate(logits, calibration_fit)).all())

    def test_calibration_matches_observed_rate(self):
        # Shifted, stretched logits mimic the effect of class weighting on a rare event.
        generator = torch.Generator().manual_seed(42)
        true_logits = -3.4 + 0.6 * torch.randn(50_000, generator=generator)
        y = (torch.rand(50_000, generator=generator) < torch.sigmoid(true_logits)).float()
        p = calibrate(1.3 * (true_logits + 3.2), fit_calibration(1.3 * (true_logits + 3.2), y))
        self.assertAlmostEqual(float(p.mean()), float(y.mean()), places=4)

    def test_threshold_maximizes_f1(self):
        generator = torch.Generator().manual_seed(42)
        p = (torch.rand(300, generator=generator) * 100).round() / 1000
        y = (torch.rand(300, generator=generator) < p * 3).float()
        best = max(metrics(y, p, float(t))["f1"] for t in p.unique())
        self.assertAlmostEqual(metrics(y, p, select_threshold(y, p))["f1"], best)

    def test_recall_uses_the_same_alert_volume(self):
        y = torch.tensor([1., 0., 1., 0., 0., 0., 0., 0., 0., 0.])
        row = recall_at_volume(y, torch.linspace(0.9, 0.1, 10), shares=(0.2,))[0]
        self.assertEqual((row["alerts"], row["cancellations_found"], row["recall"]), (2, 1, 0.5))

    def test_bootstrap_difference(self):
        generator = torch.Generator().manual_seed(42)
        y = (torch.rand(400, generator=generator) < 0.2).float()
        noise, accounts = torch.rand(400, generator=generator), torch.arange(400) // 2
        same = bootstrap_ap_difference(y, noise, noise, accounts, repetitions=20)
        self.assertEqual((same["ap_difference"], same["ci95_low"], same["ci95_high"]), (0., 0., 0.))
        better = bootstrap_ap_difference(y, y + noise, noise, accounts, repetitions=50)
        expected = metrics(y, (y + noise) / 2)["pr_auc_ap"] - metrics(y, noise)["pr_auc_ap"]
        self.assertAlmostEqual(better["ap_difference"], expected, places=5)
        self.assertGreater(better["ci95_low"], 0)

    def test_cache_depends_on_window_settings(self):
        original = data.cache_signature({"seed": 42})
        for setting in ("WINDOW", "HORIZON", "TEST_START"):
            with mock.patch.object(data, setting, 60):
                self.assertNotEqual(data.cache_signature({"seed": 42}), original)

    def test_default_architecture_counts(self):
        description = describe_model(create_model("gru", 58, 11))
        self.assertEqual(description["trainable_parameters"], 177281)
        self.assertEqual([p["parameters"] for p in description["parts"]], [54144, 99072, 23936, 129])


if __name__ == "__main__":
    unittest.main()
