"""Pilot on Iranian Churn (2020), UCI, CC BY 4.0, doi:10.24432/C5JW3Z.

Run with the project's PyTorch environment.
Features summarize months 1-9; the label records churn status at month 12.
The file has one snapshot per customer and no calendar dates for backtesting.
"""
import hashlib
import csv
import io
import json
import urllib.request
import zipfile
from pathlib import Path

import numpy as np
import torch
from torch import nn
from evaluation import metrics

OUT = Path(__file__).resolve().parent / "results" / "uci_churn"
URL = "https://archive.ics.uci.edu/static/public/563/iranian+churn+dataset.zip"
FEATURES = ["Call Failure", "Complains", "Subscription Length", "Charge Amount",
            "Seconds of Use", "Frequency of use", "Frequency of SMS", "Distinct Called Numbers", "Tariff Plan"]


def create_model(name):
    """A linear classifier or a network that learns nonlinear feature interactions."""
    if name == "logistic":
        return nn.Linear(len(FEATURES), 1).double()
    if name == "mlp":
        return nn.Sequential(nn.Linear(len(FEATURES), 64), nn.ReLU(), nn.Dropout(.1),
                             nn.Linear(64, 32), nn.ReLU(), nn.Linear(32, 1))
    raise ValueError(f"Unknown model: {name}")


def ranking_metrics(labels, scores, k=100):
    """Evaluate one contact list, retaining source-row order for tied risks."""
    k = min(k, len(labels))
    ranked = labels[scores.argsort(descending=True, stable=True)[:k]].double()
    caught = int(ranked.sum())
    positions = torch.arange(1, k+1, dtype=torch.double)
    ap = float(((ranked.cumsum(0)/positions)*ranked).sum())/max(1, min(k, int(labels.sum())))
    discounts = 1/torch.log2(positions+1)
    ideal = float(discounts[:min(k, int(labels.sum()))].sum())
    positive_ranks = torch.where(ranked > 0)[0]
    return {"k": k, "caught": caught, "precision_at_k": caught/k,
            "recall_at_k": caught/max(1, int(labels.sum())), "ap_at_k": ap,
            "ndcg_at_k": float((ranked*discounts).sum())/max(ideal, 1e-12),
            "reciprocal_rank_at_k": 1/(int(positive_ranks[0])+1) if len(positive_ranks) else 0.}


def operating_point(labels, scores):
    """Choose the cutoff maximizing the smaller of precision and recall, grouping ties."""
    ordered, idx = scores.sort(descending=True)
    ends = torch.where(torch.cat((ordered[:-1] != ordered[1:], torch.tensor([True]))))[0]
    tp = labels[idx].cumsum(0)[ends]
    precision, recall = tp/(ends+1), tp/labels.sum()
    # When cutoffs perform equally well, prefer the larger recall.
    best = torch.where(torch.minimum(precision, recall) == torch.minimum(precision, recall).max())[0][-1]
    return {"cutoff": float(ordered[ends[best]]), "validation_precision": float(precision[best]),
            "validation_recall": float(recall[best])}


def fit_models(x, y, train, valid):
    linear = create_model("logistic")
    xt, yt = x[train].double(), y[train].double()
    opt = torch.optim.LBFGS(linear.parameters(), max_iter=200, line_search_fn="strong_wolfe",
                            tolerance_grad=1e-9, tolerance_change=1e-13)
    loss_fn = nn.BCEWithLogitsLoss()
    def closure():
        opt.zero_grad()
        loss = loss_fn(linear(xt).flatten(), yt) + linear.weight.square().sum()/(2*len(yt))
        loss.backward()
        return loss
    opt.step(closure)
    network = create_model("mlp")
    opt = torch.optim.AdamW(network.parameters(), lr=.002)
    best_ap, best_epoch = -1., 0
    history = []
    for epoch in range(1, 151):
        network.train()
        for ids in train[torch.randperm(len(train))].split(128):
            opt.zero_grad()
            loss_fn(network(x[ids]).flatten(), y[ids]).backward()
            opt.step()
        network.eval()
        with torch.no_grad():
            ap = metrics(y[valid], network(x[valid]).flatten().sigmoid())["pr_auc_ap"]
        history.append({"epoch": epoch, "validation_average_precision": ap})
        if ap > best_ap:
            best_ap, best_epoch = ap, epoch
            best_state = {k:v.clone() for k,v in network.state_dict().items()}
        if epoch-best_epoch >= 20:
            break
    network.load_state_dict(best_state)
    return {"logistic": linear.eval(), "mlp": network.eval()}, best_epoch, history


def main():
    torch.set_num_threads(2)
    torch.manual_seed(42)
    OUT.mkdir(parents=True, exist_ok=True)
    archive = OUT / "source.zip"
    if not archive.exists():
        urllib.request.urlretrieve(URL, archive)
    digest = hashlib.sha256(archive.read_bytes()).hexdigest()
    if digest != "696c3a1812267980751f30d19193a1b430ac4ad76172bb089e664c96813ead66":
        raise ValueError("The downloaded archive differs from the verified UCI release.")
    with zipfile.ZipFile(archive) as bundle, bundle.open("Customer Churn.csv") as file:
        reader = csv.DictReader(io.TextIOWrapper(file, encoding="utf-8-sig"))
        reader.fieldnames = [" ".join(name.split()) for name in reader.fieldnames]
        records = list(reader)
    x = torch.tensor([[float(row[f]) for f in FEATURES] for row in records])
    y = torch.tensor([float(row["Churn"]) for row in records])
    _, groups = np.unique(x.numpy(), axis=0, return_inverse=True)
    # Frozen from the pilot's stratified group splits (5-fold seed 42, 4-fold seed 43).
    split = np.loadtxt(Path(__file__).parent/"examples"/"uci_churn_split.csv", dtype=str, skiprows=1)
    if len(split) != len(records) or set(split) != {"train", "validation", "test"}:
        raise ValueError("Invalid split manifest.")
    train, valid, test = [torch.from_numpy(np.flatnonzero(split==s)) for s in ("train","validation","test")]
    for a,b in ((train, valid), (train, test), (valid, test)):
        assert np.intersect1d(groups[a], groups[b]).size == 0
    mean, sd = x[train].mean(0), x[train].std(0,unbiased=False).clamp_min(1e-8)
    x = (x-mean)/sd
    models, best_epoch, history = fit_models(x, y, train, valid)
    results = {}
    for name, model in models.items():
        with torch.no_grad():
            scores = model(x[valid].to(next(model.parameters()).dtype)).flatten().sigmoid()
        results[name] = operating_point(y[valid], scores)
    selected = max(results, key=lambda name: min(results[name]["validation_precision"], results[name]["validation_recall"]))
    for name, model in models.items():
        with torch.no_grad():
            score = model(x[test].to(next(model.parameters()).dtype)).flatten().sigmoid()
        results[name]["test"] = metrics(y[test], score, results[name]["cutoff"])
        results[name]["ranking"] = ranking_metrics(y[test], score)
        results[name]["parameters"] = sum(p.numel() for p in model.parameters())
        c = results[name]["test"]["confusion_matrix"]
        results[name]["test"]["specificity"] = c["true_negative"]/(c["true_negative"]+c["false_positive"])
        results[name]["test"]["balanced_accuracy"] = (results[name]["test"]["recall"]+results[name]["test"]["specificity"])/2
        with (OUT/f"test_predictions_{name}.csv").open("w", newline="", encoding="utf-8") as file:
            writer = csv.writer(file)
            writer.writerow(["source_row", "actual_churn", "predicted_probability", "alert"])
            writer.writerows((int(row)+1, int(label), float(p), int(p>=results[name]["cutoff"]))
                             for row,label,p in zip(test,y[test],score))
        torch.save({"state":model.state_dict(), "features":FEATURES, "mean":mean, "std":sd,
                    "model":name, "source_sha256":digest, "cutoff":results[name]["cutoff"]}, OUT/f"{name}.pt")
    report = {"source_doi": "10.24432/C5JW3Z", "license": "CC BY 4.0", "sha256": digest,
              "features": FEATURES, "rows": len(y), "total_churn": int(y.sum()),
              "splits": {s: {"rows": len(ids), "churn": int(y[ids].sum())}
                         for s,ids in (("train",train), ("validation",valid), ("test",test))},
              "mlp_hidden_layers": [64,32], "mlp_selected_epoch": best_epoch, "seed":42,
              "training_history": history,
              "selected_on_validation": selected, "models": results}
    (OUT / "metrics.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    for name, entry in results.items():
        test_metrics = entry["test"]
        print(f"{name}: precision {test_metrics['precision']:.2%}, recall {test_metrics['recall']:.2%}")
    from export_uci_report import export
    export()


if __name__ == "__main__":
    main()
