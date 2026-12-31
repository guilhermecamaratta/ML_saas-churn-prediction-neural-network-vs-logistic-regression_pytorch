"""Compare a linear churn model and paired GRUs on observable B2B usage signals.

Run with the project Python. Outputs are local, under results/b2b_activity.
"""
import csv
import gzip
import json
import time
from datetime import date, timedelta

import torch
from torch import nn
from torch.nn import functional as F

from configuration import RESULTS, SEED, USAGE_COLUMNS, WINDOW
from data import prepare, summarize_window
from evaluation import (bootstrap_ap_difference, calibrate, fit_calibration, metrics,
                        recall_at_volume, select_threshold)
from experiment_precision_recall import behavior_features
from models import TemporalNetwork

DEST = RESULTS / "b2b_activity"
BATCH = 2048
HIDDEN = 32
SIGNALS = ["log_relative_idle", "relative_idle_capped", "active_frequency_change_14d"]
for days in (7, 30, 90):
    SIGNALS.extend(f"{field}_{days}d" for field in
                   ("active_seat_fraction_on_use_days", "squared_active_seat_fraction",
                    "core_actions_per_session", "features_per_use_day"))
SIGNALS += ["estimated_open_tickets", "mean_estimated_open_tickets_7d", "mean_estimated_open_tickets_30d",
            "active_weeks_in_last_12", "core_active_days_30d", "core_active_days_change_30d",
            "active_seat_days_change_30d", "net_integrations_change_30d", "failed_billing_days_90d"]


def extract_signals(raw, seats):
    """All intervals include the cutoff and end before any prediction target."""
    users = raw[:, :, USAGE_COLUMNS.index("active_users")]
    core = raw[:, :, USAGE_COLUMNS.index("core_actions")] > 0
    integrations = raw[:, :, USAGE_COLUMNS.index("active_integrations")]
    failed = raw[:, :, USAGE_COLUMNS.index("payment_failures")] > 0
    recent = core[:, -30:].sum(1)
    extra = torch.stack([
        (users[:, -84:].reshape(-1, 12, 7) > 0).any(2).sum(1), recent,
        recent - core[:, -60:-30].sum(1),
        (users[:, -30:].mean(1) - users[:, -60:-30].mean(1)) / seats,
        integrations[:, -1] - integrations[:, -31], failed.sum(1),
    ], dim=1)
    return torch.cat([behavior_features(raw, seats), extra], dim=1)


class ActivityGRU(TemporalNetwork):
    def __init__(self, inputs):
        super().__init__(inputs, len(USAGE_COLUMNS), hidden_size=HIDDEN, layers=1)
        # The extra task must learn from the sequence memory itself.
        self.activity = nn.Linear(HIDDEN, 1)

    def forward(self, sequence, summary):
        _, state = self.memory(sequence)
        memory = state[-1]
        churn = self.output(torch.cat([memory, summary], dim=1)).squeeze(1)
        return churn, self.activity(memory).squeeze(1)


def build_inputs(base, device):
    hist = base["history"].to(device)
    examples = base["examples"].to(device)
    training_size = len(examples)
    last_day = base["days"] - 1
    current = torch.where(base["cancellations"] > last_day)[0]
    latest = torch.stack([current, torch.full_like(current, last_day), torch.full_like(current, -1)], 1)
    examples = torch.cat([examples, latest.to(device)])
    latest_summary = torch.cat([summarize_window(base["history"], base["profile"], base["tenures"], ids, last_day)
                                for ids in current.split(BATCH)])
    latest_summary = (latest_summary - base["summary_mean"]) / base["summary_std"]
    summary = torch.cat([base["summaries"], latest_summary]).to(device)
    seats = base["profile"][:, -2].expm1().round().to(device)
    offsets = torch.arange(1 - WINDOW, 1, device=device)
    added = []
    for batch in examples.split(BATCH):
        accounts, cutoffs = batch[:, 0], batch[:, 1]
        raw = hist[accounts[:, None], cutoffs[:, None] + offsets].expm1().round()
        added.append(extract_signals(raw, seats[accounts]))
    added = torch.cat(added)
    assert added.shape[1] == len(SIGNALS) and torch.isfinite(added).all()
    splits = {k: v.to(device) for k, v in base["split"].items()}
    splits["current"] = torch.arange(training_size, len(examples), device=device)
    mean = added[splits["train"]].mean(0)
    std = added[splits["train"]].std(0).clamp_min(0.01)
    inputs = torch.cat([summary, (added - mean) / std], 1)
    # Future activity is a supervised target, built only for training examples.
    # Days after a cancelled subscription have zero product use in the dataset.
    tr = splits["train"]
    next_week = examples[tr, 1, None] + torch.arange(1, 8, device=device)
    assert next_week.max() < examples[splits["validation"], 1].min()
    active_target = torch.full((len(examples),), float("nan"), device=device)
    active_target[tr] = (hist[examples[tr, 0, None], next_week, USAGE_COLUMNS.index("active_users")] > 0).float().mean(1)
    return hist, examples, inputs, added, splits, active_target, mean.cpu(), std.cpu()


def train_linear(x, y):
    model = nn.Linear(x.shape[1], 1, device=x.device, dtype=torch.float64)
    nn.init.zeros_(model.weight)
    nn.init.zeros_(model.bias)
    x = x.double()
    objective = nn.BCEWithLogitsLoss(pos_weight=(1 - y).sum() / y.sum())
    opt = torch.optim.LBFGS(model.parameters(), max_iter=180, line_search_fn="strong_wolfe")

    def closure():
        opt.zero_grad()
        error = objective(model(x).flatten(), y.double()) + 1e-4 * model.weight.square().sum()
        error.backward()
        return error

    opt.step(closure)
    return model.float().eval()


def train_network(inputs, examples, splits, active_target, get_sequence, auxiliary_weight,
                  *, validation_score=None):
    torch.manual_seed(SEED)
    device = inputs.device
    model = ActivityGRU(inputs.shape[1]).to(device)
    tr, val = splits["train"], splits["validation"]
    labels = examples[:, 2].float()
    loss_fn = nn.BCEWithLogitsLoss(pos_weight=(1 - labels[tr]).sum() / labels[tr].sum())
    opt = torch.optim.AdamW(model.parameters(), lr=0.001, weight_decay=0.01)
    history = []
    best_score = -1.
    best_epoch = 0
    generator = torch.Generator(device=device).manual_seed(SEED)
    for epoch in range(1, 11):
        model.train()
        for rows in tr[torch.randperm(len(tr), generator=generator, device=device)].split(BATCH):
            risk, activity = model(get_sequence(rows), inputs[rows])
            loss = loss_fn(risk, labels[rows])
            if auxiliary_weight:
                loss = loss + auxiliary_weight * F.binary_cross_entropy_with_logits(activity, active_target[rows])
            opt.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.)
            opt.step()
        model.eval()
        with torch.no_grad():
            logits = torch.cat([model(get_sequence(rows), inputs[rows])[0] for rows in val.split(BATCH)])
        if validation_score is None:
            score = metrics(labels[val].cpu(), logits.sigmoid().cpu())["pr_auc_ap"]
            metric_name = "AP"
        else:
            score = validation_score(labels[val].cpu(), logits.cpu())
            metric_name = validation_score.__name__
        history.append(score)
        print(f"Auxiliary weight {auxiliary_weight:g}, epoch {epoch}: validation {metric_name} {score:.5f}", flush=True)
        if score > best_score + 0.0001:
            best_score, best_epoch = score, epoch
            best = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        if epoch - best_epoch >= 3:
            break
    model.load_state_dict(best)
    return model.eval(), history, best_epoch


def synced_time(device):
    if device.type == "cuda":
        torch.cuda.synchronize()
    return time.perf_counter()


def main():
    DEST.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(6)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        torch.set_float32_matmul_precision("high")
    base = prepare()
    hist, ex, x, signals, split, aux, mean, std = build_inputs(base, device)
    seq_mean, seq_std = (base[k].to(device) for k in ("sequence_mean", "sequence_std"))
    days = torch.arange(1 - WINDOW, 1, device=device)

    def sequence(rows):
        obs = ex[rows]
        return (hist[obs[:, 0, None], obs[:, 1, None] + days].float() - seq_mean) / seq_std

    y = ex[:, 2].float()
    dates = [(date.fromisoformat(base["start"]) + timedelta(days=i)).isoformat() for i in range(base["days"])]
    # Export human-readable derived telemetry, including the latest active accounts.
    with gzip.open(DEST / "account_signals.csv.gz", "wt", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["customer_id", "reference_date", *SIGNALS])
        for ids in torch.arange(len(ex), device=device).split(8192):
            for (account, day, _), values in zip(ex[ids].tolist(), signals[ids].tolist()):
                writer.writerow([f"C{account+1:06d}", dates[day], *[format(v, ".7g") for v in values]])
    print("Observable indicator table ready.", flush=True)
    report = {"signature": base["signature"], "compute": str(device), "batch": BATCH, "seed": SEED,
              "gru_hidden": HIDDEN, "signal_names": SIGNALS, "models": {}}
    scores = {}
    for name in ("logistic", "gru", "gru_multitask"):
        start = synced_time(device)
        if name == "logistic":
            model = train_linear(x[split["train"]], y[split["train"]])
            history, epoch = [], None
        else:
            model, history, epoch = train_network(x, ex, split, aux, sequence, 0.5 if name == "gru_multitask" else 0.)
        fit_seconds = synced_time(device) - start

        @torch.no_grad()
        def predict(rows):
            if name == "logistic":
                return model(x[rows]).flatten()
            return model(sequence(rows), x[rows])[0]

        val, test = split["validation"], split["test"]
        val_logits = torch.cat([predict(ids) for ids in val.split(BATCH)]).cpu()
        calibration = fit_calibration(val_logits, y[val].cpu())
        probabilities = calibrate(val_logits, calibration)
        threshold = select_threshold(y[val].cpu(), probabilities)
        vp = metrics(y[val], probabilities, threshold)
        start = synced_time(device)
        test_logits = torch.cat([predict(ids) for ids in test.split(BATCH)])
        test_risk = calibrate(test_logits, calibration)
        scoring_seconds = synced_time(device) - start
        test_risk = test_risk.cpu()
        scores[name] = test_risk
        yl = y[test].cpu()
        time_slices = {}
        for day in ex[test, 1].unique().tolist():
            mask = (ex[test, 1] == day).cpu()
            time_slices[dates[day]] = recall_at_volume(yl[mask], test_risk[mask], shares=(0.05,))[0]
        report["models"][name] = {
            "fit_seconds": fit_seconds, "test_score_seconds": scoring_seconds,
            "validation_ap_history": history, "best_epoch": epoch,
            "validation": vp, "test": metrics(yl, test_risk, threshold),
            "fixed_workload": recall_at_volume(yl, test_risk), "by_date_top5pct": time_slices,
        }
        print(name, report["models"][name]["fixed_workload"][1], f"fit {fit_seconds:.1f}s", flush=True)
        torch.save({"name": name, "state": {k:v.cpu() for k,v in model.state_dict().items()},
                    "calibration": calibration, "threshold": threshold, "dataset_signature": base["signature"],
                    "extra_mean": mean, "extra_std": std, "summary_names": base["summary_names"] + SIGNALS,
                    "hidden_size": HIDDEN}, DEST / f"{name}.pt")
        current = split["current"]
        current_p = calibrate(torch.cat([predict(ids) for ids in current.split(BATCH)]).cpu(), calibration)
        with (DEST / f"current_{name}.csv").open("w", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            writer.writerow(["customer_id", "reference_date", "churn_risk_30d", "flagged"])
            accounts = ex[current, 0].cpu()
            for i in current_p.argsort(descending=True).tolist():
                p = float(current_p[i])
                writer.writerow([f"C{int(accounts[i])+1:06d}", dates[-1], f"{p:.8f}", int(p>=threshold)])
    report["paired_test_ap"] = {
        other: bootstrap_ap_difference(yl, scores["gru_multitask"], scores[other], ex[test, 0], seed=SEED)
        for other in ("logistic", "gru")}
    (DEST / "metrics.json").write_text(json.dumps(report, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
