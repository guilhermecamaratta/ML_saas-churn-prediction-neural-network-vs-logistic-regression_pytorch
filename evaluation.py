"""PyTorch ranking and classification metrics for rare cancellation events."""

import torch
from torch.nn import functional as F


def metrics(y, probabilities, threshold=0.5):
    y, p = y.float().cpu(), probabilities.float().cpu().clamp(1e-6, 1 - 1e-6)
    if not ((y == 0) | (y == 1)).all():
        raise ValueError("Expected binary labels (0 or 1).")
    order = torch.argsort(p, descending=True)
    ys, ps = y[order], p[order]
    positives, negatives = y.sum(), (1 - y).sum()
    cumulative_tp = ys.cumsum(0)
    cumulative_fp = (1 - ys).cumsum(0)
    # Equal scores belong to the same point on the curve regardless of their order.
    group_end = torch.cat([ps[:-1] != ps[1:], torch.tensor([True])])
    tp, fp = cumulative_tp[group_end], cumulative_fp[group_end]
    recall = tp / positives.clamp_min(1)
    precision = tp / (tp + fp).clamp_min(1)
    ap = ((recall - torch.cat([torch.zeros(1), recall[:-1]])) * precision).sum()
    tpr = torch.cat([torch.zeros(1), recall])
    fpr = torch.cat([torch.zeros(1), fp / negatives.clamp_min(1)])
    auc = torch.trapezoid(tpr, fpr) if positives > 0 and negatives > 0 else None
    pred = p >= threshold
    tp = int((pred & (y == 1)).sum())
    fp = int((pred & (y == 0)).sum())
    fn = int((~pred & (y == 1)).sum())
    tn = int((~pred & (y == 0)).sum())
    precision = tp / max(tp + fp, 1)
    recall_num = tp / max(tp + fn, 1)
    return {
        "samples": len(y), "churn_rate": float(y.mean()),
        "pr_auc_ap": float(ap), "roc_auc": float(auc) if auc is not None else None,
        "brier": float((p - y).square().mean()), "log_loss": float(F.binary_cross_entropy(p, y)),
        "precision": precision, "recall": recall_num,
        "f1": 2 * precision * recall_num / max(precision + recall_num, 1e-12),
        "accuracy": (tp + tn) / len(y), "threshold": float(threshold),
        "confusion_matrix": {"true_positive": tp, "false_positive": fp,
                             "false_negative": fn, "true_negative": tn},
    }


def select_threshold(y, p):
    candidates = torch.linspace(0.01, 0.8, 100)
    pred = p[:, None] >= candidates[None, :]
    positives = y[:, None] == 1
    tp = (pred & positives).sum(0)
    fp = (pred & ~positives).sum(0)
    fn = (~pred & positives).sum(0)
    f1 = 2 * tp / (2 * tp + fp + fn).clamp_min(1)
    return float(candidates[f1.argmax()])


def fit_calibration(logits, y):
    # Fit the probability scale on validation observations, keeping the test set separate.
    # Inference tensors do not track gradients. Clone them before fitting
    # the two calibration parameters with autograd.
    logits, y = logits.float().cpu().detach().clone(), y.float().cpu().clone()
    scale = torch.nn.Parameter(torch.tensor(0.))
    bias = torch.nn.Parameter(torch.tensor(0.))
    optimizer = torch.optim.Adam([scale, bias], lr=0.04)
    for _ in range(160):
        loss = F.binary_cross_entropy_with_logits(logits * scale.exp() + bias, y)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        with torch.no_grad():
            scale.clamp_(-3, 3)
    return {"scale": float(scale.detach().exp()), "bias": float(bias.detach())}


def calibrate(logits, calibration_fit):
    return torch.sigmoid(logits.float() * calibration_fit["scale"] + calibration_fit["bias"])


def top_by_date(y, p, cutoffs, capacity=100):
    result = []
    for cutoff in cutoffs.unique(sorted=True):
        mask = cutoffs == cutoff
        target_label, risk = y[mask], p[mask]
        k = min(capacity, len(target_label))
        found = float(target_label[risk.topk(k).indices].sum())
        rate = float(target_label.float().mean())
        result.append({"reference_day": int(cutoff), "contacts": k,
                          "cancellations_found": int(found), "precision_top100": found / k,
                          "lift_top100": found / k / rate if rate else None})
    return result
