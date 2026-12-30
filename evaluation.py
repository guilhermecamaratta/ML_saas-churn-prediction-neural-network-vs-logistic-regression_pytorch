"""PyTorch ranking and classification metrics for rare cancellation events."""

import math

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
        "samples": len(y), "churn_rate": float(y.mean()), "mean_predicted_risk": float(p.mean()),
        "pr_auc_ap": float(ap), "roc_auc": float(auc) if auc is not None else None,
        "brier": float((p - y).square().mean()),
        # Brier score of giving every account the observed churn rate.
        "constant_risk_brier": float(y.mean() * (1 - y.mean())), "log_loss": float(F.binary_cross_entropy(p, y)),
        "precision": precision, "recall": recall_num,
        "f1": 2 * precision * recall_num / max(precision + recall_num, 1e-12),
        "accuracy": (tp + tn) / len(y), "threshold": float(threshold),
        "confusion_matrix": {"true_positive": tp, "false_positive": fp,
                             "false_negative": fn, "true_negative": tn},
    }


def select_threshold(y, p):
    """Return the score with the highest F1, trying every distinct score as the cutoff."""
    y, p = y.float().cpu(), p.float().cpu()
    order = torch.argsort(p, descending=True)
    ys, ps = y[order], p[order]
    group_end = torch.cat([ps[:-1] != ps[1:], torch.tensor([True])])
    alerts = torch.arange(1, len(ps) + 1)[group_end]
    tp = ys.cumsum(0)[group_end]
    # 2*TP + FP + FN equals the number of alerts plus the number of actual positives.
    f1 = 2 * tp / (alerts + ys.sum()).clamp_min(1)
    return float(ps[group_end][f1.argmax()])


def fit_calibration(logits, y):
    # Fit the probability scale on validation observations, keeping the test set separate.
    # Inference tensors do not track gradients. Clone them before fitting
    # the two calibration parameters with autograd.
    logits, y = logits.double().cpu().detach().clone(), y.double().cpu().clone()
    parameters = torch.zeros(2, dtype=torch.double, requires_grad=True)
    # This is a small two-parameter fit, so L-BFGS can run until it converges.
    # At the optimum the mean predicted risk matches the observed validation churn rate.
    optimizer = torch.optim.LBFGS([parameters], max_iter=200, tolerance_grad=1e-10,
                                  tolerance_change=1e-14, line_search_fn="strong_wolfe")

    def closure():
        optimizer.zero_grad()
        log_scale, bias = parameters.unbind()
        loss = F.binary_cross_entropy_with_logits(logits * log_scale.exp() + bias, y)
        # A tiny penalty keeps the fit finite when the classes are perfectly separable.
        loss = loss + 1e-6 * parameters.square().sum()
        loss.backward()
        return loss

    optimizer.step(closure)
    log_scale, bias = parameters.detach().tolist()
    return {"scale": math.exp(log_scale), "bias": bias}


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


def recall_at_volume(y, p, shares=(0.01, 0.05, 0.10, 0.20)):
    """Measure recall when every model raises the same number of alerts."""
    ranked = y[p.argsort(descending=True)]
    result = []
    for share in shares:
        alerts = max(1, round(share * len(y)))
        found = int(ranked[:alerts].sum())
        result.append({"share_of_samples": share, "alerts": alerts, "cancellations_found": found,
                       "recall": found / max(int(y.sum()), 1), "precision": found / alerts})
    return result


def bootstrap_ap_difference(y, first, second, accounts, repetitions=500, seed=42):
    """Estimate a 95% interval for AP(first) - AP(second), resampling whole accounts.

    An account can appear on several dates. Drawing accounts instead of rows keeps
    those correlated observations together. Both models see the same draws.
    """
    y = y.double().cpu()
    _, group = accounts.cpu().unique(return_inverse=True)
    n = int(group.max()) + 1
    rankings = []
    for p in (first.cpu(), second.cpu()):
        order = p.argsort(descending=True)
        rankings.append((order, torch.cat([p[order][:-1] != p[order][1:], torch.tensor([True])])))

    def weighted_ap(ranking, weights):
        order, group_end = ranking
        tp = (weights * y)[order].cumsum(0)[group_end]
        alerts = weights[order].cumsum(0)[group_end]
        gained = torch.diff(tp, prepend=torch.zeros(1, dtype=torch.double))
        return float((gained * tp / alerts.clamp_min(1)).sum() / tp[-1].clamp_min(1))

    def difference(weights):
        return weighted_ap(rankings[0], weights) - weighted_ap(rankings[1], weights)

    generator = torch.Generator().manual_seed(seed)
    draws = torch.tensor([
        difference(torch.randint(n, (n,), generator=generator).bincount(minlength=n).double()[group])
        for _ in range(repetitions)
    ], dtype=torch.double)
    low, high = torch.quantile(draws, torch.tensor([0.025, 0.975], dtype=torch.double)).tolist()
    return {"ap_difference": difference(torch.ones_like(y)), "ci95_low": low, "ci95_high": high,
            "repetitions": repetitions, "resampled_unit": "account"}
