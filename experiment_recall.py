"""Improve churn recall at a fixed contact budget on the existing chronological split.

Run after experiment_b2b_activity.py. Use only the observed 90-day history as
input. Fit on training rows, select operating policies on validation, then
evaluate them on the same two historical test dates used by the earlier work.
"""
import json
import math
from datetime import date, timedelta

import torch
from torch import nn

from configuration import HORIZON, MODELS, PLANS, RESULTS, SEED, USAGE_COLUMNS, WINDOW
from data import prepare, summarize_window
from evaluation import calibrate, fit_calibration, metrics
from experiment_b2b_activity import (
    ActivityGRU, BATCH, DEST as ACTIVITY_MODELS, SIGNALS, build_inputs, extract_signals, train_linear, train_network,
)
from models import create_model


DEST = RESULTS / "recall_experiment"
BUDGET = 0.20
TARGET = 0.75
PRECISION_FLOOR = 0.0871  # Published baseline precision, used as an additional operating policy.
HALF_LIVES = (7, 30)


def engagement_signals(raw, plans, seats):
    """Give recent observations more weight. A quiet day contributes no sessions."""
    columns = {name: raw[:, :, i] for i, name in enumerate(USAGE_COLUMNS)}
    sessions = columns["sessions"]
    users = columns["active_users"]
    integrations = columns["active_integrations"]
    age = torch.arange(raw.size(1) - 1, -1, -1, device=raw.device)
    result = {}
    for days in HALF_LIVES:
        weight = torch.exp2(-age.float() / days)
        session_total = (sessions * weight).sum(1)
        use_days = ((users > 0) * weight).sum(1)
        # A one-unit floor stabilizes ratios when the last observed session was long ago.
        def add(name, value):
            result[f"{name}_halflife_{days}d"] = value

        add("minutes_per_session", (columns["usage_minutes"] * weight).sum(1) / session_total.clamp_min(1))
        add("actions_per_session", (columns["core_actions"] * weight).sum(1) / session_total.clamp_min(1))
        add("seat_adoption_on_active_days", (users * weight).sum(1) / (seats * use_days.clamp_min(1)))
        add("features_per_active_day", (columns["features_used"] * weight).sum(1) / use_days.clamp_min(1))
        add("log_session_volume", session_total.log1p())
        # Plans have different typical integration counts. Interactions allow each
        # plan its own slope for persistently low or declining integration use.
        for i, plan in enumerate(PLANS):
            add(f"{plan}_mean_integrations", plans[:, i] * (integrations * weight).sum(1) / weight.sum())
            add(f"{plan}_share_days_no_integrations", plans[:, i] * ((integrations == 0) * weight).sum(1) / weight.sum())
    for signal in ("minutes_per_session", "actions_per_session", "seat_adoption_on_active_days"):
        result[f"{signal}_recent_change"] = result[f"{signal}_halflife_7d"] - result[f"{signal}_halflife_30d"]
    return torch.stack(list(result.values()), dim=1), list(result)


def queue_mask(scores, dates, accounts, share):
    """Rank each reference date separately. Lower account ID breaks exact risk ties."""
    mask = torch.zeros_like(scores, dtype=torch.bool)
    for day in dates.unique():
        ids = torch.where(dates == day)[0]
        ids = ids[accounts[ids].argsort(stable=True)]
        ranked = ids[scores[ids].argsort(descending=True, stable=True)]
        mask[ranked[:math.ceil(len(ids) * share)]] = True
    return mask


def counts(y, alerts):
    caught = int(y[alerts].sum())
    total = int(y.sum())
    n = int(alerts.sum())
    return {"rows": len(y), "positives": total, "alerts": n, "caught": caught,
            "false_alerts": n - caught, "precision": caught / max(1, n), "recall": caught / max(1, total)}


def operating_policies(y, p):
    """Freeze both cutoffs on validation, treating tied scores as one decision."""
    ordered, idx = p.sort(descending=True, stable=True)
    ends = torch.where(torch.cat((ordered[:-1] != ordered[1:], torch.tensor([True]))))[0]
    tp = y[idx].cumsum(0)[ends]
    recall = tp / y.sum()
    precision = tp / (ends + 1)
    eligible = torch.where(precision >= PRECISION_FLOOR)[0]
    return {"target_recall": float(ordered[ends[torch.where(recall >= TARGET)[0][0]]]),
            "precision_floor": float(ordered[ends[eligible[-1]]]) if len(eligible) else None,
            "any_validation_cutoff_meets_joint_goal": bool(((precision >= TARGET) & (recall >= TARGET)).any())}


def evaluate(y, p, days, accounts, policies):
    primary = queue_mask(p, days, accounts, BUDGET)
    result = {"daily_top_20pct": counts(y, primary),
              "daily_top_5pct": counts(y, queue_mask(p, days, accounts, .05)),
              "average_precision": metrics(y, p)["pr_auc_ap"],
              "at_validation_recall_cutoff": counts(y, p >= policies["target_recall"]),
              "at_validation_precision_floor_cutoff": None}
    if policies["precision_floor"] is not None:
        result["at_validation_precision_floor_cutoff"] = counts(y, p >= policies["precision_floor"])
    return result, primary


def paired_change(y, accounts, new, previous):
    """Paired recall interval conditional on the realized daily queues and test positives."""
    pos = y.bool()
    if accounts[pos].unique().numel() != int(pos.sum()):
        raise ValueError("The paired interval expects one cancellation per positive account.")
    change = new[pos].double() - previous[pos].double()
    diff = float(change.mean())
    margin = 1.96 * float(change.std()) / math.sqrt(len(change))
    return {"newly_caught": int((change == 1).sum()), "no_longer_caught": int((change == -1).sum()),
            "net_caught": int(change.sum()), "recall_difference": diff,
            "approx_95pct_paired_interval": [diff - margin, diff + margin]}


def batch_logits(model, kind, x, get_sequence):
    if kind == "original_logistic":
        return model(None, x)
    if kind == "logistic":
        return model(x).flatten()
    if kind == "original_gru":
        return model(get_sequence(), x)
    return model(get_sequence(), x)[0]


@torch.no_grad()
def check_extra_month(base, candidates, report, previous_mean, previous_sd, mean, sd):
    """Score the next monthly snapshot after validation outcomes have fully matured."""
    ex = base["examples"]
    val, test = base["split"]["validation"], base["split"]["test"]
    day = int(ex[val, 1].max()) + HORIZON
    if day + HORIZON > int(ex[test, 1].min()) or day in ex[:, 1].unique().tolist():
        # The additional window must fit entirely in the unused gap.
        return None
    accounts = torch.where(base["cancellations"] > day)[0]
    device = mean.device
    seq_mean, seq_sd = (base[k].to(device) for k in ("sequence_mean", "sequence_std"))
    previous_mean, previous_sd = previous_mean.to(device), previous_sd.to(device)
    scores = {name: [] for name in candidates}
    for ids in accounts.split(BATCH):
        basic = summarize_window(base["history"], base["profile"], base["tenures"], ids, day)
        basic = ((basic - base["summary_mean"]) / base["summary_std"]).to(device)
        logged = base["history"][ids, day - WINDOW + 1:day + 1].float().to(device)
        sequence = (logged - seq_mean) / seq_sd
        raw = logged.expm1().round()
        profile = base["profile"][ids].to(device)
        seats = profile[:, -2].expm1().round()
        activity = (extract_signals(raw, seats) - previous_mean) / previous_sd
        extra, _ = engagement_signals(raw, profile[:, :len(PLANS)], seats)
        expanded = torch.cat([basic, activity, (extra - mean) / sd], 1)
        for name, (model, width, kind) in candidates.items():
            logits = batch_logits(model, kind, expanded[:, :width], lambda: sequence)
            scores[name].append(calibrate(logits, report["models"][name]["calibration"]).cpu())
    # Only after all scores exist, look forward to evaluate actual cancellations.
    labels = (base["cancellations"][accounts] <= day + HORIZON).float()
    dates = torch.full_like(accounts, day)
    queues = {}
    start = date.fromisoformat(base["start"])
    result = {"reference_date": (start + timedelta(days=day)).isoformat(),
              "label_end_date": (start + timedelta(days=day + HORIZON)).isoformat(), "models": {}}
    for name, parts in scores.items():
        result["models"][name], queues[name] = evaluate(labels, torch.cat(parts), dates, accounts,
                                                         report["models"][name]["policies"])
    result["paired_changes"] = {
        family: paired_change(labels, accounts, queues["engagement_" + family], queues[selection["previous"]])
        for family, selection in report["validation_selection"].items()}
    return result


def main():
    DEST.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(SEED)
    torch.set_num_threads(6)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        torch.set_float32_matmul_precision("high")
    base = prepare()
    hist, ex, standard, _, split, aux, previous_mean, previous_sd = build_inputs(base, device)
    offsets = torch.arange(1 - WINDOW, 1, device=device)
    profile = base["profile"].to(device)
    seq_mean, seq_sd = (base[k].to(device) for k in ("sequence_mean", "sequence_std"))

    def logged_window(obs):
        return hist[obs[:, 0, None], obs[:, 1, None] + offsets].float()

    def sequence(ids):
        return (logged_window(ex[ids]) - seq_mean) / seq_sd

    signals = []
    for obs in ex.split(BATCH):
        customer = profile[obs[:, 0]]
        features, names = engagement_signals(logged_window(obs).expm1().round(), customer[:, :len(PLANS)],
                                              customer[:, -2].expm1().round())
        signals.append(features)
    extra = torch.cat(signals)
    if not torch.isfinite(extra).all():
        raise ValueError("Non-finite engagement indicators.")
    tr, val = split["train"], split["validation"]
    mean = extra[tr].mean(0)
    sd = extra[tr].std(0).clamp_min(.01)
    expanded = torch.cat([standard, (extra - mean) / sd], 1)
    y = ex[:, 2].float()
    val_days, val_accounts = ex[val, 1].cpu(), ex[val, 0].cpu()

    def recall_at_capacity(labels, scores):
        return counts(labels, queue_mask(scores, val_days, val_accounts, BUDGET))["recall"]

    print(f"Fitting both candidates with {expanded.shape[1]} inputs on {device}.", flush=True)
    linear = train_linear(expanded[tr], y[tr])
    network, history, epoch = train_network(expanded, ex, split, aux, sequence, 0.,
                                            validation_score=recall_at_capacity)
    # Logistic models consume summary inputs only. Recurrent models also read the daily history.
    candidates = {}
    for family in ("logistic", "gru"):
        saved = torch.load(MODELS / f"{family}.pt", weights_only=True, map_location="cpu")
        if saved["preprocessing"]["signature"] != base["signature"]:
            raise ValueError("Published checkpoint and dataset differ.")
        model = create_model(family, **saved["configuration"]).to(device)
        model.load_state_dict(saved["state"])
        candidates["original_" + family] = (model.eval(), standard[:, :len(base["summary_names"])],
                                             "original_" + family, saved["calibration"])
    for key in ("logistic", "gru", "gru_multitask"):
        saved = torch.load(ACTIVITY_MODELS / f"{key}.pt", weights_only=True, map_location="cpu")
        if (saved["dataset_signature"] != base["signature"] or saved["summary_names"] != base["summary_names"] + SIGNALS
                or not torch.allclose(saved["extra_mean"], previous_mean, atol=1e-5)
                or not torch.allclose(saved["extra_std"], previous_sd, atol=1e-5)):
            raise ValueError("B2B preprocessing differs from the fitted checkpoint.")
        model = nn.Linear(standard.shape[1], 1) if key == "logistic" else ActivityGRU(standard.shape[1])
        model.load_state_dict(saved["state"])
        candidates["activity_" + key] = (model.to(device).eval(), standard, key, saved["calibration"])
    candidates["engagement_logistic"] = (linear, expanded, "logistic", None)
    candidates["engagement_gru"] = (network, expanded, "gru", None)

    @torch.no_grad()
    def predict(model, inputs, kind, ids):
        logits = []
        for batch in ids.split(BATCH):
            output = batch_logits(model, kind, inputs[batch], lambda: sequence(batch))
            logits.append(output.cpu())
        return torch.cat(logits)

    report = {"dataset_signature": base["signature"], "daily_budget": BUDGET, "recall_target": TARGET,
              "validation_precision_floor": PRECISION_FLOOR, "new_signal_names": names,
              "gru_validation_recall_history": history, "selected_gru_epoch": epoch, "models": {}}
    for name, (model, inputs, kind, calibration) in candidates.items():
        raw = predict(model, inputs, kind, val)
        if calibration is None:
            calibration = fit_calibration(raw, y[val].cpu())
        p = calibrate(raw, calibration)
        policy = operating_policies(y[val].cpu(), p)
        scores, _ = evaluate(y[val].cpu(), p, val_days, val_accounts, policy)
        report["models"][name] = {"calibration": calibration, "policies": policy, "validation": scores}
        if name.startswith("engagement_"):
            torch.save({"state": {k: t.cpu() for k, t in model.state_dict().items()}, "kind": kind,
                        "dataset_signature": base["signature"], "summary_names": base["summary_names"] + SIGNALS + names,
                        "activity_mean": previous_mean, "activity_std": previous_sd, "engagement_mean": mean.cpu(),
                        "engagement_std": sd.cpu(), "calibration": calibration, "policies": policy}, DEST / f"{kind}.pt")

    def validation_caught(name):
        return report["models"][name]["validation"]["daily_top_20pct"]["caught"]

    champions = {}
    for family in ("logistic", "gru"):
        prior = [name for name in candidates if family in name and not name.startswith("engagement_")]
        best_prior = max(prior, key=validation_caught)
        best = max([best_prior, "engagement_" + family], key=validation_caught)
        champions[family] = {"previous": best_prior, "selected": best}
    report["validation_selection"] = champions
    # Test labels are first evaluated after selection and all thresholds are frozen.
    test = split["test"]
    yt, dates, accounts = y[test].cpu(), ex[test, 1].cpu(), ex[test, 0].cpu()
    queues = {}
    for name, (model, inputs, kind, _) in candidates.items():
        entry = report["models"][name]
        p = calibrate(predict(model, inputs, kind, test), entry["calibration"])
        entry["test"], queues[name] = evaluate(yt, p, dates, accounts, entry["policies"])
        entry["daily_results"] = {}
        for day in dates.unique().tolist():
            key = (date.fromisoformat(base["start"]) + timedelta(days=day)).isoformat()
            daily = dates == day
            entry["daily_results"][key] = counts(yt[daily], queues[name][daily])
    for family, selected in champions.items():
        candidate = queues["engagement_" + family]
        selected["new_vs_previous"] = paired_change(yt, accounts, candidate, queues[selected["previous"]])
        selected["new_vs_original"] = paired_change(yt, accounts, candidate, queues["original_" + family])
    fitted = {name: (model, inputs.shape[1], kind) for name, (model, inputs, kind, _) in candidates.items()}
    report["additional_month"] = check_extra_month(base, fitted, report, previous_mean, previous_sd, mean, sd)
    out = DEST / "metrics.json"
    out.write_text(json.dumps(report, indent=2, allow_nan=False), encoding="utf-8")
    print(out, flush=True)


if __name__ == "__main__":
    main()
