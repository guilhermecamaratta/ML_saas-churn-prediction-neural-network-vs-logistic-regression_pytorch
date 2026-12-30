"""Check metric edge cases, temporal boundaries and gradient flow."""

import sys
import unittest
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from evaluation import metrics, calibrate, fit_calibration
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

    def test_default_architecture_counts(self):
        description = describe_model(create_model("gru", 58, 11))
        self.assertEqual(description["trainable_parameters"], 177281)
        self.assertEqual([p["parameters"] for p in description["parts"]], [54144, 99072, 23936, 129])


if __name__ == "__main__":
    unittest.main()
