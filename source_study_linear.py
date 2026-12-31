"""Fit the logistic regression baseline for the source study."""
import argparse
from pathlib import Path

import joblib
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("work", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    load = lambda name: np.load(args.work / (name + ".npy"), mmap_mode="r")
    x, y = load("train"), load("labels")
    model = make_pipeline(StandardScaler(), LogisticRegression(C=.1, max_iter=400))
    model.fit(x, y)
    joblib.dump(model, args.output / "logistic.joblib")
    for split in ("validation", "test"):
        np.save(args.work / f"logistic_{split}.npy", model.predict_proba(load(split))[:,1])


if __name__ == "__main__":
    main()
