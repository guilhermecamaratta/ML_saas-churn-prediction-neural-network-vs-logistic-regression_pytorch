"""Score a CSV of observed customer indicators using a saved PyTorch classifier."""
import argparse
import csv
from pathlib import Path

import torch

from experiment_uci_churn import FEATURES, OUT, create_model


def predict(input_path, output_path, name):
    if input_path.resolve() == output_path.resolve():
        raise ValueError("Choose an output path different from the input CSV.")
    checkpoint = torch.load(OUT/f"{name}.pt",map_location="cpu",weights_only=True)
    if checkpoint["features"] != FEATURES or checkpoint["model"] != name:
        raise ValueError("Checkpoint model or feature order differs from the scorer.")
    with input_path.open(encoding="utf-8-sig",newline="") as file:
        reader=csv.DictReader(file)
        reader.fieldnames=[" ".join(c.split()) for c in reader.fieldnames]
        rows=list(reader)
    if not rows:
        raise ValueError("The input CSV contains no customer rows.")
    x=torch.tensor([[float(r[c]) for c in FEATURES] for r in rows])
    if not torch.isfinite(x).all() or (x<0).any():
        raise ValueError("Customer indicators must contain finite, nonnegative values.")
    x=(x-checkpoint["mean"])/checkpoint["std"]
    model=create_model(name).eval()
    model.load_state_dict(checkpoint["state"])
    with torch.inference_mode():
        probabilities=model(x.to(next(model.parameters()).dtype)).flatten().sigmoid()
    with output_path.open("w",encoding="utf-8",newline="") as file:
        writer=csv.writer(file)
        writer.writerow(["input_row","churn_probability","alert"])
        writer.writerows((i+1,float(p),int(p>=checkpoint["cutoff"])) for i,p in enumerate(probabilities))


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input",type=Path,required=True)
    parser.add_argument("--output",type=Path,required=True)
    parser.add_argument("--model",choices=["logistic","mlp"],default="mlp")
    args=parser.parse_args()
    predict(args.input,args.output,args.model)
