"""Protect tied cutoff handling, ranking metrics and checkpoint scoring."""
import csv
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import torch

from experiment_uci_churn import FEATURES, create_model, operating_point, ranking_metrics
from predict_uci_churn import predict


class UciChurnTests(unittest.TestCase):
    def test_tied_scores_receive_one_decision(self):
        labels = torch.tensor([1., 0., 1.])
        scores = torch.full((3,), .6)
        point = operating_point(labels,scores)
        self.assertAlmostEqual(point["validation_precision"],2/3)
        self.assertEqual(point["validation_recall"],1.)

    def test_ranking_includes_missed_positives_in_denominator(self):
        r = ranking_metrics(torch.tensor([1.,0.,1.,1.]),torch.tensor([.9,.8,.7,.6]),2)
        self.assertEqual(r["precision_at_k"],.5)
        self.assertAlmostEqual(r["recall_at_k"],1/3)
        self.assertEqual(r["ap_at_k"],.5)

    def test_csv_inference_uses_saved_scaling_and_cutoff(self):
        with tempfile.TemporaryDirectory() as temporary:
            folder=Path(temporary)
            model=create_model("logistic")
            with torch.no_grad():
                model.weight.zero_()
                model.bias.zero_()
            torch.save({"state":model.state_dict(),"features":FEATURES,"model":"logistic",
                        "mean":torch.zeros(len(FEATURES)),"std":torch.ones(len(FEATURES)),
                        "cutoff":.4},folder/"logistic.pt")
            input_path, output_path=folder/"input.csv", folder/"output.csv"
            with input_path.open("w",newline="") as file:
                writer=csv.writer(file)
                writer.writerow(FEATURES)
                writer.writerow([1]*len(FEATURES))
            with patch("predict_uci_churn.OUT",folder):
                predict(input_path,output_path,"logistic")
                with self.assertRaises(ValueError):
                    predict(input_path,input_path,"logistic")
            with output_path.open(newline="") as file:
                row=next(csv.DictReader(file))
            self.assertEqual(float(row["churn_probability"]),.5)
            self.assertEqual(row["alert"],"1")
