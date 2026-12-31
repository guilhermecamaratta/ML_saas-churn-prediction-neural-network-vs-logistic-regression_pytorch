"""Audit a joint 75% churn precision/recall target on the original time split.

Run after experiment_b2b_activity.py. Only validation selects deployable cutoffs.
The exhaustive test frontier is descriptive and never selects a deployed model.
"""
import json

import torch
from torch import nn
from torch.nn import functional as F

from configuration import MODELS, RESULTS, SEED, WINDOW
from data import prepare
from evaluation import calibrate, fit_calibration
from experiment_b2b_activity import ActivityGRU, BATCH, DEST, build_inputs
from models import create_model

GOAL = 0.75


def operating_point(y, score, cutoff):
    alerted = score >= cutoff
    tp = int(y[alerted].sum())
    return {"cutoff": cutoff, "alerts": int(alerted.sum()), "true_positives": tp,
            "precision": tp / max(1, int(alerted.sum())), "recall": tp / int(y.sum())}


def frontier(y, scores):
    # All rows with the same score receive the same decision.
    p, order = scores.sort(descending=True)
    ends = torch.where(torch.cat([p[:-1] != p[1:], torch.tensor([True])]))[0]
    tp = y[order].double().cumsum(0)[ends]
    precision, recall = tp / (ends + 1), tp / y.sum()
    eligible = torch.where(recall >= GOAL)[0]
    i = eligible[precision[eligible].argmax()]
    best = operating_point(y, scores, float(p[ends[i]]))
    return {"distinct_cutoffs": len(ends), "best_precision_at_target_recall": best,
            "joint_pass": bool(((precision >= GOAL) & (recall >= GOAL)).any())}


def fit_focal_head(x, y, train):
    """A new weighted focal-loss head emphasizes training cases that remain difficult."""
    mean = x[train].mean(0)
    sd = x[train].std(0).clamp_min(0.01)
    x = (x - mean) / sd
    model = nn.Linear(x.shape[1], 1, device=x.device)
    nn.init.zeros_(model.weight)
    nn.init.zeros_(model.bias)
    opt = torch.optim.AdamW(model.parameters(), lr=0.003)
    pos_weight = (1 - y[train]).sum() / y[train].sum()
    rng = torch.Generator(device=x.device).manual_seed(SEED)
    for _ in range(12):
        for rows in train[torch.randperm(len(train), generator=rng, device=x.device)].split(4096):
            label = y[rows]
            ce = F.binary_cross_entropy_with_logits(model(x[rows]).flatten(), label, reduction="none")
            modulation = (-torch.expm1(-ce)).square()
            loss = ((1 + label * (pos_weight - 1)) * modulation * ce).mean()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
    with torch.no_grad():
        return model(x).flatten().cpu()


def main():
    torch.set_num_threads(6)
    torch.manual_seed(SEED)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        torch.set_float32_matmul_precision("high")
    base = prepare()
    hist, ex, x, _, splits, _, _, _ = build_inputs(base, device)
    y = ex[:, 2].float()
    v, t = (splits[s].cpu() for s in ("validation", "test"))
    val_y, test_y = y.cpu()[v], y.cpu()[t]
    report = {}

    def record(name, scores):
        val = frontier(val_y, scores[v])
        cutoff = val["best_precision_at_target_recall"]["cutoff"]
        result = {"validation": val, "test_at_validation_cutoff": operating_point(test_y, scores[t], cutoff),
                  "test_frontier_diagnostic": frontier(test_y, scores[t])}
        report[name] = result
        print(name, result["test_at_validation_cutoff"], flush=True)

    def record_focal(name, inputs):
        raw = fit_focal_head(inputs, y, splits["train"])
        adjustment = fit_calibration(raw[v], val_y)
        record(name, calibrate(raw, adjustment))

    record_focal("logistic_focal", x)
    offsets = torch.arange(1 - WINDOW, 1, device=device)
    mean, sd = base["sequence_mean"].to(device), base["sequence_std"].to(device)
    evaluations = torch.cat([splits["validation"], splits["test"]])
    for name in ("original_logistic", "original_gru", "logistic", "gru", "gru_multitask"):
        original = name.startswith("original_")
        key = name.removeprefix("original_")
        ck = torch.load((MODELS if original else DEST) / f"{key}.pt", weights_only=True, map_location="cpu")
        signature = ck["preprocessing"]["signature"] if original else ck["dataset_signature"]
        if signature != base["signature"]:
            raise ValueError(f"{name} was fitted on another dataset")
        if original:
            model = create_model(key, **ck["configuration"])
        else:
            model = nn.Linear(x.shape[1], 1) if key == "logistic" else ActivityGRU(x.shape[1])
        model.load_state_dict(ck["state"])
        model = model.to(device).eval()
        # The compact GRU also supplies the fixed recurrent memory for a new head.
        refit = name == "gru"
        indices = torch.cat([splits["train"], evaluations]) if refit else evaluations
        memory = torch.empty((len(ex), model.memory.hidden_size), device=device) if refit else None
        all_scores = torch.empty(len(ex), device="cpu")
        with torch.no_grad():
            for rows in indices.split(BATCH):
                obs = ex[rows]
                summary = x[rows]
                if key == "logistic":
                    logits = model(None, summary[:, :base["summaries"].shape[1]]) if original else model(summary).flatten()
                else:
                    sequence = (hist[obs[:, 0, None], obs[:, 1, None] + offsets].float() - mean) / sd
                    if original:
                        logits = model(sequence, summary[:, :base["summaries"].shape[1]])
                    else:
                        _, state = model.memory(sequence)
                        logits = model.output(torch.cat([state[-1], summary], 1)).flatten()
                        if refit:
                            memory[rows] = state[-1]
                all_scores[rows.cpu()] = calibrate(logits, ck["calibration"]).cpu()
        record(name, all_scores)
        if refit:
            # The historical rows alone have labels. Avoid touching unfilled current rows.
            historical = len(base["examples"])
            record_focal("gru_frozen_focal", torch.cat([x[:historical], memory[:historical]], 1))
    payload = {"target": GOAL, "validation_rows": len(v), "test_rows": len(t),
               "test_cancellations": int(test_y.sum()), "dataset_signature": base["signature"],
               "models": report}
    (RESULTS / "joint_precision_recall.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
