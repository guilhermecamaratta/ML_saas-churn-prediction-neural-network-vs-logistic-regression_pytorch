"""Audit the full set of targets and check recency for a sample of accounts."""

import json
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from configuration import CACHE, DATA, RESULTS, HORIZON


if __name__ == "__main__":
    base = torch.load(CACHE / "tensors.pt", weights_only=True, map_location="cpu")
    examples = base["examples"]
    accounts, dates, y = examples.unbind(1)
    events = base["cancellations"][accounts]
    assert (events > dates).all(), "An account had already canceled at prediction time."
    expected = ((events > dates) & (events <= dates + HORIZON)).long()
    assert torch.equal(y, expected), "The label does not match the next 30 days."
    train, val, test = [examples[base["split"][g], 1] for g in ("train", "validation", "test")]
    assert train.max() + HORIZON < val.min()
    assert val.max() + HORIZON < test.min()
    assert (dates + HORIZON < base["days"]).all(), "A label has an incomplete observation horizon."
    assert base["summaries"].shape[1] == 58
    assert torch.isfinite(base["summaries"]).all()

    # Recency resets to zero on active days and advances by one on idle days.
    indices = torch.randperm(base["customers"], generator=torch.Generator().manual_seed(42))[:2000]
    history = torch.expm1(base["history"][indices]).round().long()
    active = history[:, :, 0] > 0
    recency = history[:, :, 9]
    valid_days = torch.arange(base["days"])[None, :] <= base["cancellations"][indices, None]
    assert (recency[active & valid_days] == 0).all()
    absent = ~active[:, 1:] & valid_days[:, 1:]
    assert (recency[:, 1:][absent] == (recency[:, :-1] + 1)[absent]).all()
    manifest = json.loads((DATA / "manifest.json").read_text(encoding="utf-8"))
    result = {"status": "PASSED", "distinct_customers": base["customers"],
                 "usage_csv_rows": manifest["usage_rows"], "supervised_samples": len(examples),
                 "accounts_audited_for_recency": len(indices),
                 "rules": ["30-day future target", "active accounts at cutoff", "complete horizon",
                            "time splits with label gaps", "58 finite indicators", "recency matches usage"]}
    (RESULTS / "data_validation.json").write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(result, ensure_ascii=False, indent=2))
