"""Check the published MLP walkthrough without requiring local model checkpoints."""
import json
import unittest

from PIL import Image, ImageSequence

from animate_uci_network import ASSETS, FRAME_MS, TOTAL, curve_position


class UciAnimationTests(unittest.TestCase):
    def setUp(self):
        self.example = json.loads((ASSETS / "uci-network.json").read_text(encoding="utf-8"))

    def test_dial_finishes_at_the_saved_probability_and_alert_cutoff(self):
        report = ASSETS.parent / "examples" / "uci_metrics.json"
        mlp = json.loads(report.read_text(encoding="utf-8"))["models"]["mlp"]
        _, score, risk = curve_position(self.example, 6.)
        self.assertAlmostEqual(score, self.example["logit"])
        self.assertAlmostEqual(risk, self.example["probability"], places=6)
        self.assertEqual(self.example["cutoff"], mlp["cutoff"])
        self.assertEqual(risk >= mlp["cutoff"], self.example["flagged"])

    def test_gif_is_a_complete_loop_with_the_expected_timing(self):
        with Image.open(ASSETS / "uci-network.gif") as gif:
            self.assertEqual(gif.info["loop"], 0)
            self.assertEqual(list(gif.size), self.example["dimensions"])
            self.assertEqual(gif.n_frames, TOTAL)
            self.assertEqual(gif.n_frames, self.example["gif_frames"])
            duration = sum(f.info["duration"] for f in ImageSequence.Iterator(gif))
            self.assertEqual(duration, TOTAL * FRAME_MS)
            self.assertEqual(duration / 1000, self.example["duration_seconds"])
