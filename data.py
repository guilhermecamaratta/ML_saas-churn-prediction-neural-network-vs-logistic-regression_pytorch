"""Read the CSV files and build observation windows and targets on opposite sides of a cutoff."""

import csv
import hashlib
import json
from datetime import date, timedelta
from itertools import islice

import torch
from torch.nn import functional as F
from torch.utils.data import Dataset

from configuration import (
    DATA, CACHE, RESULTS, USAGE_COLUMNS, PLANS, SEGMENTS, WINDOW,
    HORIZON, STRIDE, TRAIN_END, VALIDATION_START, VALIDATION_END, TEST_START, create_directories,
)


# The longest mean covers the full observation window.
SUMMARY_DAYS = (7, 30, WINDOW)


def cache_signature(manifest):
    """Identify the CSVs and every setting that shapes windows, labels and splits."""
    settings = [WINDOW, HORIZON, STRIDE, TRAIN_END, VALIDATION_START, VALIDATION_END, TEST_START, USAGE_COLUMNS]
    return hashlib.sha256(json.dumps([manifest, settings], sort_keys=True).encode()).hexdigest()


def summarize_window(history, profile, tenures, accounts, cutoff):
    """Compute the baseline indicators from the same 90 days that the GRU sees."""
    window = history[accounts, cutoff - WINDOW + 1:cutoff + 1].float()
    latest = window[:, -1]
    means = [window[:, -days:, :9].mean(dim=1) for days in SUMMARY_DAYS]
    trend = means[0] - window[:, -14:-7, :9].mean(dim=1)
    active_days = (window[:, -30:, 0] > 0).float().mean(dim=1, keepdim=True)
    customer_tenure = torch.log1p(tenures[accounts].float() + cutoff).unsqueeze(1)
    return torch.cat([latest, *means, trend, active_days, profile[accounts], customer_tenure], dim=1)


def summary_names():
    names = [f"latest_{column}" for column in USAGE_COLUMNS]
    for days in SUMMARY_DAYS:
        names += [f"mean_{days}d_{column}" for column in USAGE_COLUMNS[:9]]
    names += [f"trend_7d_{column}" for column in USAGE_COLUMNS[:9]]
    return names + ["active_day_fraction_30d", *[f"plan_{p}" for p in PLANS],
                    *[f"segment_{s}" for s in SEGMENTS], "seats", "monthly_fee", "customer_tenure_days"]


def prepare():
    create_directories()
    manifest = json.loads((DATA / "manifest.json").read_text(encoding="utf-8"))
    signature = cache_signature(manifest)
    cache_path = CACHE / "tensors.pt"
    if cache_path.exists():
        cache = torch.load(cache_path, weights_only=True, map_location="cpu")
        if cache["signature"] == signature:
            # Verify the CSVs too. A manual edit must invalidate the cache.
            if all(hashlib.file_digest((DATA / name).open("rb"), "sha256").hexdigest() == info["sha256"]
                   for name, info in manifest["files"].items()):
                print("CSV checksums verified. Reusing cached tensors.", flush=True)
                return cache
        del cache

    for name, info in manifest["files"].items():
        with (DATA / name).open("rb") as file:
            if hashlib.file_digest(file, "sha256").hexdigest() != info["sha256"]:
                raise ValueError(f"{name} changed after generation. Check its contents before training.")

    n, days = manifest["customers"], manifest["days"]
    start = date.fromisoformat(manifest["start"])
    with (DATA / "customers.csv").open(encoding="utf-8", newline="") as file:
        customers = list(csv.DictReader(file))
    if len(customers) != n or len({c["customer_id"] for c in customers}) != n:
        raise ValueError("The customer table must contain exactly one row per customer.")
    index = {c["customer_id"]: i for i, c in enumerate(customers)}
    tenures = torch.tensor([(start - date.fromisoformat(c["signup_date"])).days for c in customers])
    monthly_fees = torch.tensor([float(c["monthly_fee"]) for c in customers])
    profile = torch.cat([
        F.one_hot(torch.tensor([PLANS.index(c["plan"]) for c in customers]), len(PLANS)),
        F.one_hot(torch.tensor([SEGMENTS.index(c["segment"]) for c in customers]), len(SEGMENTS)),
        torch.log1p(torch.tensor([[float(c["seats"]), float(c["monthly_fee"])] for c in customers])),
    ], dim=1).float()
    cancellations = torch.full((n,), days + HORIZON + 1, dtype=torch.long)
    with (DATA / "subscriptions.csv").open(encoding="utf-8", newline="") as file:
        for row in csv.DictReader(file):
            if row["event"] == "ended_without_renewal":
                cancellations[index[row["customer_id"]]] = (date.fromisoformat(row["date"]) - start).days

    # 1. Read the original CSVs. The tensor cache speeds up subsequent runs.
    history = torch.zeros((n, days, len(USAGE_COLUMNS)), dtype=torch.float32)
    dates = {(start + timedelta(days=d)).isoformat(): d for d in range(days)}
    count = 0
    with (DATA / "daily_usage.csv").open(encoding="utf-8", newline="", buffering=4 * 1024 * 1024) as file:
        reader = csv.reader(file)
        header = next(reader)
        if header != ["customer_id", "date", *USAGE_COLUMNS]:
            raise ValueError("The daily_usage.csv header does not match the data dictionary.")
        while rows := list(islice(reader, 100_000)):
            accounts = torch.tensor([index[l[0]] for l in rows])
            day_indices = torch.tensor([dates[l[1]] for l in rows])
            values = torch.tensor([[float(v) for v in l[2:]] for l in rows])
            if not torch.isfinite(values).all() or (values < 0).any():
                raise ValueError("Daily usage contains missing, negative or nonfinite values.")
            history[accounts, day_indices] = torch.log1p(values)
            count += len(rows)
            if count % 2_000_000 == 0:
                print(f"Read {count:,} CSV rows.", flush=True)
    if count != manifest["usage_rows"]:
        raise ValueError("The usage row count does not match the manifest.")

    # 2. Build features from the past and labels from the following 30 days.
    examples, summaries, groups = [], [], []
    split_dates = {"train": [], "validation": [], "test": []}
    for cutoff in range(WINDOW - 1, days - HORIZON, STRIDE):
        if cutoff + HORIZON <= TRAIN_END:
            group = "train"
        elif cutoff >= VALIDATION_START and cutoff + HORIZON <= VALIDATION_END:
            group = "validation"
        elif cutoff >= TEST_START:
            group = "test"
        else:
            continue  # This gap keeps label windows from crossing split boundaries.
        accounts = torch.where(cancellations > cutoff)[0]
        labels = ((cancellations[accounts] > cutoff) & (cancellations[accounts] <= cutoff + HORIZON)).long()
        examples.append(torch.stack([accounts, torch.full_like(accounts, cutoff), labels], dim=1))
        # Work in chunks to limit the number of sequences held in memory.
        summaries.append(torch.cat([summarize_window(history, profile, tenures, batch, cutoff)
                                  for batch in accounts.split(4096)]))
        groups += [group] * len(accounts)
        split_dates[group].append((start + timedelta(days=cutoff)).isoformat())
    if not all(split_dates.values()):
        raise ValueError("A split has no reference dates. Review WINDOW, HORIZON and the split boundaries.")
    examples, summaries = torch.cat(examples), torch.cat(summaries)
    split = {g: torch.tensor([i for i, name in enumerate(groups) if name == g])
               for g in split_dates}

    # 3. Fit normalization statistics on training data only.
    train = split["train"]
    summary_mean = summaries[train].mean(dim=0)
    summary_std = summaries[train].std(dim=0).clamp_min(0.05)
    last_observed_day = int(examples[train, 1].max())
    summed, squares = torch.zeros(len(USAGE_COLUMNS)), torch.zeros(len(USAGE_COLUMNS))
    total = 0
    for accounts in torch.arange(n).split(4096):
        past = history[accounts, :last_observed_day + 1].float()
        valid = torch.arange(last_observed_day + 1)[None, :] <= cancellations[accounts, None]
        values = past[valid]
        summed += values.sum(dim=0)
        squares += values.square().sum(dim=0)
        total += len(values)
    sequence_mean = summed / total
    sequence_std = (squares / total - sequence_mean.square()).clamp_min(0.0025).sqrt()
    cache = {
        "signature": signature, "history": history, "profile": profile,
        "tenures": tenures, "monthly_fees": monthly_fees, "cancellations": cancellations,
        "examples": examples, "summaries": (summaries - summary_mean) / summary_std,
        "split": split, "summary_mean": summary_mean, "summary_std": summary_std,
        "sequence_mean": sequence_mean, "sequence_std": sequence_std,
        "start": start.isoformat(), "days": days, "customers": n, "summary_names": summary_names(),
    }
    torch.save(cache, cache_path)
    with (DATA / "samples.csv").open("w", encoding="utf-8", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(["customer_id", "reference_date", "label_end_date", "split", "churn_30d", "days_since_last_use", "never_used"])
        recencies = torch.expm1(history[examples[:, 0], examples[:, 1], 9:11]).round().int().tolist()
        for (account, cutoff, y), group, (recency, never) in zip(examples.tolist(), groups, recencies):
            writer.writerow([f"C{account + 1:06d}", (start + timedelta(days=cutoff)).isoformat(),
                               (start + timedelta(days=cutoff + HORIZON)).isoformat(), group, y, recency, never])
    statistics = {g: {"samples": len(ids), "churn": float(examples[ids, 2].float().mean()),
                        "reference_dates": split_dates[g]} for g, ids in split.items()}
    (RESULTS / "temporal_split.json").write_text(json.dumps(statistics, indent=2), encoding="utf-8")
    print(json.dumps(statistics, indent=2), flush=True)
    return cache


class ChurnWindows(Dataset):
    def __init__(self, base, indices):
        self.history = base["history"]
        self.examples = base["examples"][indices]
        self.summaries = base["summaries"][indices]
        self.mean = base["sequence_mean"]
        self.std_dev = base["sequence_std"]
        self.days = torch.arange(WINDOW, device=self.history.device)

    def __len__(self):
        return len(self.examples)

    def __getitems__(self, indices):
        # DataLoader calls this method for a batch. PyTorch gathers all its windows at once.
        indices = torch.as_tensor(indices, device=self.examples.device)
        accounts, cutoffs, y = self.examples[indices].unbind(dim=1)
        days = cutoffs[:, None] - WINDOW + 1 + self.days
        sequences = self.history[accounts[:, None], days].float()
        return (sequences - self.mean) / self.std_dev, self.summaries[indices], y.float()

    def __getitem__(self, index):
        return tuple(v[0] for v in self.__getitems__([index]))


def keep_batch(batch):
    return batch
