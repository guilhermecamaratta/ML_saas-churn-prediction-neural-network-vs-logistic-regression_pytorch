"""Compare two feature-augmented classifiers with the saved churn models.

Run after the original experiment. All features end at the snapshot date and
use at most its 90 observed days. The original checkpoints remain available.
"""
import json

import torch
from torch.nn import functional as F

from configuration import MODELS, RESULTS, USAGE_COLUMNS, WINDOW
from data import prepare
from evaluation import calibrate, fit_calibration, metrics, recall_at_volume, select_threshold
from models import create_model


def behavior_features(raw, seats):
    """Compute ratios from raw counts, rather than ratios of logged means."""
    def signal(name):
        return raw[:, :, USAGE_COLUMNS.index(name)]

    users = signal("active_users")
    active = (users > 0).float()
    sessions = signal("sessions")
    actions = signal("core_actions")
    features = signal("features_used")
    recency = signal("days_since_last_use")[:, -1]
    # Estimate the account's typical frequency before the most recent fortnight.
    prior_frequency = active[:, :-14].mean(1)
    relative_idle = recency * prior_frequency
    columns = [torch.log1p(relative_idle), relative_idle.clamp(max=8),
               active[:, -14:].mean(1) - prior_frequency]
    for days in (7, 30, 90):
        visits = active[:, -days:].sum(1).clamp_min(1)
        per_seat = users[:, -days:].sum(1) / (visits * seats)
        per_session = actions[:, -days:].sum(1) / sessions[:, -days:].sum(1).clamp_min(1)
        columns.extend([per_seat, per_seat.square(), per_session,
                        features[:, -days:].sum(1) / visits])
    # Unknown backlog at day one: start from zero, floor the observable balance
    # at zero, and describe only the backlog implied by this observation window.
    balance = (signal("tickets_opened") - signal("tickets_resolved")).cumsum(1)
    backlog = balance - balance.cummin(1).values.clamp_max(0)
    columns.extend([backlog[:, -1], backlog[:, -7:].mean(1), backlog[:, -30:].mean(1)])
    return torch.stack(columns, dim=1)


@torch.no_grad()
def collect(base, saved, device):
    networks = {}
    for name, checkpoint in saved.items():
        if checkpoint["preprocessing"]["signature"] != base["signature"]:
            raise ValueError("Dataset and checkpoint signatures differ.")
        model = create_model(name, **checkpoint["configuration"]).to(device)
        model.load_state_dict(checkpoint["state"])
        networks[name] = model.eval()
    extras, scores = [], {name: [] for name in networks}
    offsets = torch.arange(1 - WINDOW, 1)
    for rows in torch.arange(len(base["examples"])).split(1024):
        accounts, dates, _ = base["examples"][rows].T
        logged = base["history"][accounts[:, None], dates[:, None] + offsets].float()
        seats = torch.expm1(base["profile"][accounts, -2]).round()
        extras.append(behavior_features(logged.expm1().round(), seats))
        sequence = ((logged - base["sequence_mean"]) / base["sequence_std"]).to(device)
        summary = base["summaries"][rows].to(device)
        for name, model in networks.items():
            scores[name].append(model(sequence, summary).cpu())
    return torch.cat(extras), {name: torch.cat(parts) for name, parts in scores.items()}


def fit_head(inputs, labels, train, device):
    # A linear risk head. For the GRU, its original sequence score is an
    # additional predictor and the recurrent network stays frozen.
    x = inputs.to(device)
    mean, sd = x[train].mean(0), x[train].std(0).clamp_min(0.01)
    x = ((x - mean) / sd).double()
    xt, yt = x[train], labels[train].to(device=device, dtype=torch.float64)
    pos_weight = (1 - yt).sum() / yt.sum()
    weights = torch.zeros(x.shape[1], device=device, dtype=x.dtype, requires_grad=True)
    bias = torch.zeros((), device=device, dtype=x.dtype, requires_grad=True)
    optimizer = torch.optim.LBFGS([weights, bias], max_iter=180, line_search_fn="strong_wolfe")

    def closure():
        optimizer.zero_grad()
        loss = F.binary_cross_entropy_with_logits(xt @ weights + bias, yt, pos_weight=pos_weight)
        loss = loss + 1e-4 * weights.square().sum()
        loss.backward()
        return loss

    optimizer.step(closure)
    return (x @ weights + bias).detach().float().cpu()


def main():
    torch.set_num_threads(6)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    base = prepare()
    saved = {n: torch.load(MODELS / f"{n}.pt", weights_only=True, map_location="cpu")
             for n in ("logistic", "gru")}
    print("Extracting past-only behavior features and frozen scores...", flush=True)
    extra, logits = collect(base, saved, device)
    labels = base["examples"][:, 2].float()
    train, val = base["split"]["train"], base["split"]["validation"]
    common = torch.cat([base["summaries"], extra], dim=1)
    report = {}
    for name in saved:
        inputs = common if name == "logistic" else torch.cat([common, logits[name][:, None]], dim=1)
        print(f"Fitting {name} risk head...", flush=True)
        improved = fit_head(inputs, labels, train, device)
        for version, score in (("original", logits[name]), ("augmented", improved)):
            if version == "original":
                calibration, threshold = saved[name]["calibration"], saved[name]["threshold"]
            else:
                calibration = fit_calibration(score[val], labels[val])
                threshold = select_threshold(labels[val], calibrate(score[val], calibration))
            prob = calibrate(score, calibration)
            key = f"{name}_{version}"
            report[key] = {}
            for split in ("validation", "test"):
                idx = base["split"][split]
                y, p = labels[idx], prob[idx]
                report[key][split] = {"metrics": metrics(y, p, threshold),
                                      "fixed_workload": recall_at_volume(y, p)}
            print(key, report[key]["test"]["fixed_workload"][1], flush=True)
    destination = RESULTS / "precision_recall_experiment.json"
    destination.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(destination)


if __name__ == "__main__":
    main()
