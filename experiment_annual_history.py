"""Paired 90- vs 365-day study on a continuation of the original synthetic cohort."""
import importlib
import json
from datetime import timedelta

import torch
from torch import nn

from configuration import CACHE, DATA, RESULTS, SEED
from data import cache_signature
from experiment_recall import BUDGET, counts, paired_change, queue_mask


DEST = RESULTS / "annual_history"
DAYS = 730
DATES = {"train": [364, 394, 424, 454, 484, 514], "validation": [574], "test": [634, 664, 694]}
# The final three blocks span exactly 90 days. The nine older blocks cover 275.
LENGTHS = [31] * 5 + [30] * 7


def make_dataset():
    manifest = json.loads((DATA / "manifest.json").read_text(encoding="utf-8"))
    cache = torch.load(CACHE / "tensors.pt", mmap=True, map_location="cpu", weights_only=True)
    if manifest["days"] != 365 or cache["signature"] != cache_signature(manifest):
        raise ValueError("Expected the cached original one-year experiment.")
    start, plan, segment, seats, fee, tenure, end, raw = importlib.import_module("1_generate_data").simulate(
        manifest["customers"], DAYS, manifest["seed"])
    # Replaying the stream for longer must reproduce every observed first-year
    # activity row and termination, not just an aggregate churn rate.
    original_end = cache["cancellations"]
    if not torch.equal(torch.where((end >= 0) & (end < 365), end, -1),
                       torch.where(original_end < 365, original_end, -1)):
        raise ValueError("First-year cancellation dates changed.")
    profile = torch.cat([nn.functional.one_hot(plan, 3), nn.functional.one_hot(segment, 4),
                         seats.log1p()[:, None], fee.log1p()[:, None]], dim=1)
    if not torch.allclose(profile, cache["profile"]) or not torch.equal(tenure, cache["tenures"]):
        raise ValueError("First-year customer attributes changed.")
    verified = 0
    days = torch.arange(365)
    for ids in torch.arange(len(end)).split(512):
        observed = days[None, :] <= original_end[ids, None]
        actual = raw[ids, :365][observed]
        expected = cache["history"][ids][observed].expm1().round().int()
        if not torch.equal(actual, expected):
            raise ValueError("First-year activity changed.")
        verified += len(actual)
    if verified != manifest["usage_rows"]:
        raise ValueError("Observed-row count differs from the original dataset.")
    del cache
    print(f"Verified {verified:,} original observations. Preparing paired windows.", flush=True)
    result = {}
    for split, cutoffs in DATES.items():
        sequences, profiles, records = [], [], []
        for day in cutoffs:
            alive = torch.where((end < 0) | (end > day))[0]
            for ids in alive.split(1024):
                # Use only recorded product and support counts from the past.
                past = raw[ids, day-364:day+1, :9].float()
                bins = []
                for block in past.split(LENGTHS, dim=1):
                    sums = block.sum(1)
                    per_session = sums[:, [2, 3]] / sums[:, 1:2].clamp_min(1)
                    active = (block[:, :, 0] > 0).float().mean(1, keepdim=True)
                    bins.append(torch.cat([block.mean(1).log1p(), per_session, active], 1))
                sequences.append(torch.stack(bins, 1))
                profiles.append(torch.cat([profile[ids], (tenure[ids, None] + day).float().log1p(),
                                           past[:, -7:].mean(1).log1p(), past[:, -1].log1p()], 1))
                label = (end[ids] > day) & (end[ids] <= day + 30)
                records.append(torch.stack([ids, torch.full_like(ids, day), label.long()], 1))
        result[split] = tuple(torch.cat(parts) for parts in (sequences, profiles, records))
    iso_dates = {s: [(start + timedelta(days=d)).isoformat() for d in ds] for s, ds in DATES.items()}
    return result, {"verified_first_year_activity_rows": verified, "accounts": len(end), "simulated_days": DAYS,
                    "cutoffs": iso_dates, "source_signature": cache_signature(manifest)}


class HistoryModel(nn.Module):
    def __init__(self, family, signals, context):
        super().__init__()
        self.gru = nn.GRU(signals, 32, batch_first=True) if family == "gru" else None
        width = 32 if self.gru is not None else 12 * signals
        self.output = nn.Linear(context + width, 1)

    def forward(self, x, context):
        if self.gru is not None:
            _, state = self.gru(x)
            x = state[-1]
        return self.output(torch.cat([x.flatten(1), context], 1)).flatten()


def score(model, split):
    x, context, meta = split
    model.eval()
    with torch.no_grad():
        logits = torch.cat([model(a, b) for a, b in zip(x.split(2048), context.split(2048))])
    queue = queue_mask(logits, meta[:, 1], meta[:, 0], BUDGET)
    return counts(meta[:, 2], queue), queue


def main():
    DEST.mkdir(parents=True, exist_ok=True)
    data, report = make_dataset()
    torch.set_num_threads(4)
    train_x, context, _ = data["train"]
    # A common train-only scale makes shared recent observations identical.
    center = train_x[:, -3:].mean((0, 1))
    scale = train_x[:, -3:].std((0, 1)).clamp_min(.01)
    mean, sd = context.mean(0), context.std(0).clamp_min(.01)
    normalized = {s: ((x-center)/scale, (c-mean)/sd, m) for s, (x,c,m) in data.items()}
    del data
    report["models"] = {}
    best_models = {}
    for window in (90, 365):
        # Keep architecture, recent inputs and training rows fixed. Mask the
        # older nine blocks for the 90-day control in training and inference.
        mask = torch.ones(1, 12, 1)
        if window == 90:
            mask[:, :-3] = 0
        train, valid = [(x*mask, c, m) for x,c,m in (normalized["train"], normalized["validation"])]
        x, c, meta = train
        y = meta[:, 2].float()
        loss_fn = nn.BCEWithLogitsLoss(pos_weight=(1-y).sum()/y.sum())
        for family in ("logistic", "gru"):
            key = f"{family}_{window}"
            torch.manual_seed(SEED)
            rng = torch.Generator().manual_seed(SEED)
            model = HistoryModel(family, x.shape[2], c.shape[1])
            opt = torch.optim.AdamW(model.parameters(), lr=.002)
            best, history = -1, []
            for epoch in range(1, 13):
                model.train()
                for ids in torch.randperm(len(y), generator=rng).split(2048):
                    opt.zero_grad(set_to_none=True)
                    loss = loss_fn(model(x[ids], c[ids]), y[ids])
                    loss.backward()
                    nn.utils.clip_grad_norm_(model.parameters(), 1.)
                    opt.step()
                stats, _ = score(model, valid)
                history.append(stats["recall"])
                if stats["caught"] > best:
                    best, best_epoch = stats["caught"], epoch
                    best_state = {k:v.detach().clone() for k,v in model.state_dict().items()}
                if epoch - best_epoch >= 3:
                    break
            model.load_state_dict(best_state)
            best_models[key] = model, mask
            report["models"][key] = {"best_epoch": best_epoch, "validation_recalls": history}
            torch.save({"state": best_state, "family": family, "window": window, "signal_mean": center,
                        "signal_std": scale, "context_mean": mean, "context_std": sd}, DEST / f"{key}.pt")
            print(key, "best validation recall", max(history), flush=True)
    # Both windows and all four best epochs are fixed before evaluating test outcomes.
    x, c, meta = normalized["test"]
    queues = {}
    for key, (model, mask) in best_models.items():
        stats, queues[key] = score(model, (x*mask, c, meta))
        report["models"][key]["test"] = stats
        report["models"][key]["by_day"] = {d: counts(meta[meta[:,1]==d,2], queues[key][meta[:,1]==d])
                                          for d in DATES["test"]}
    report["paired_changes"] = {f: paired_change(meta[:,2], meta[:,0], queues[f+"_365"], queues[f+"_90"])
                                for f in ("logistic","gru")}
    path = DEST / "metrics.json"
    path.write_text(json.dumps(report, indent=2, allow_nan=False), encoding="utf-8")
    print(path, flush=True)


if __name__ == "__main__":
    main()
