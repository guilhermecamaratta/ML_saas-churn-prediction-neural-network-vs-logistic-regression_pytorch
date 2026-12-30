"""Train both candidates and select the one with the highest validation average precision."""

import argparse
import csv
import json
import platform
import time

import torch
from torch import nn
from torch.utils.data import DataLoader

from evaluation import (metrics, fit_calibration, calibrate, select_threshold, top_by_date,
                        recall_at_volume, bootstrap_ap_difference)
from configuration import CACHE, MODELS, RESULTS, USAGE_COLUMNS, MODEL_NAMES, GRU_DESCRIPTION, create_directories
from data import ChurnWindows, keep_batch
from models import create_model, describe_model
from monitoring import GPUMonitor


def load_batches(base, group, size, shuffle=False):
    dataset = ChurnWindows(base, base["split"][group])
    return DataLoader(dataset, batch_size=size, shuffle=shuffle, num_workers=0,
                      collate_fn=keep_batch, generator=torch.Generator().manual_seed(42))


@torch.inference_mode()
def predict(model, batches, device):
    model.eval()
    predictions, labels = [], []
    for sequence, summary, y in batches:
        logits = model(sequence.to(device), summary.to(device))
        predictions.append(logits.float().cpu())
        labels.append(y.cpu())
    return torch.cat(predictions), torch.cat(labels)


def converged_baseline(base):
    """Solve Logistic Regression on all training rows, without class weights or early stopping.

    The epoch-based baseline stops when validation AP stalls. This reference shows
    whether the comparison depends on where that training happened to stop.
    """
    def rows(group):
        index = base["split"][group]
        return base["summaries"][index].double(), base["examples"][index, 2].double()

    x, y = rows("train")
    weights = torch.zeros(x.shape[1] + 1, dtype=torch.double, device=x.device, requires_grad=True)
    optimizer = torch.optim.LBFGS([weights], max_iter=150, tolerance_grad=1e-8, line_search_fn="strong_wolfe")

    def closure():
        optimizer.zero_grad()
        loss = nn.functional.binary_cross_entropy_with_logits(x @ weights[1:] + weights[0], y)
        loss = loss + 1e-4 * weights[1:].square().sum()
        loss.backward()
        return loss

    optimizer.step(closure)
    scores = {}
    for group in ("validation", "test"):
        x, y = rows(group)
        scores[group] = torch.sigmoid(x @ weights.detach()[1:] + weights.detach()[0]).float().cpu(), y.float().cpu()
    return scores


def train(args):
    # 1. Set up the device and load the chronological splits.
    create_directories()
    torch.set_num_threads(8)
    torch.manual_seed(42)
    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise SystemExit("CUDA is unavailable. Run setup_environment.ps1 and use the project virtual environment.")
    if device.type == "cuda":
        torch.cuda.manual_seed_all(42)
        torch.backends.cudnn.benchmark = True
        torch.backends.cudnn.allow_tf32 = True
        torch.set_float32_matmul_precision("high")
    base = torch.load(CACHE / "tensors.pt", weights_only=True, map_location="cpu")
    model_config = {"inputs": base["summaries"].shape[1],
                          "daily_features": len(USAGE_COLUMNS),
                          "hidden_size": args.hidden_size, "layers": args.layers}
    metadata = {k: base[k] for k in ("signature", "summary_mean", "summary_std",
                                     "sequence_mean", "sequence_std", "summary_names")}
    # Keep history in GPU memory when it fits to avoid copying every batch.
    # Pass --data-on-cpu to keep it in system RAM and transfer one batch at a time.
    residency = "RAM"
    if device.type == "cuda" and not args.data_on_cpu:
        required = sum(base[k].numel() * base[k].element_size() for k in
                          ("history", "examples", "summaries", "sequence_mean", "sequence_std"))
        free_memory, _ = torch.cuda.mem_get_info()
        if required < free_memory * 0.55:
            for key in ("history", "examples", "summaries", "sequence_mean", "sequence_std"):
                base[key] = base[key].to(device)
            base["split"] = {k: v.to(device) for k, v in base["split"].items()}
            residency = "VRAM"
    print(f"Training on {device} with history in {residency} and a batch size of {args.batch}.", flush=True)
    training_batches = load_batches(base, "train", args.batch, True)
    validation = load_batches(base, "validation", args.batch)
    test = load_batches(base, "test", args.batch)
    train_y = base["examples"][base["split"]["train"], 2].float()
    weight = ((1 - train_y).sum() / train_y.sum().clamp_min(1)).to(device)
    if train_y.sum() == 0 or train_y.sum() == len(train_y):
        raise ValueError("Training requires examples of both classes.")
    # The training set contains far more renewals than cancellations.
    # Weight positive examples so missing a cancellation contributes more to the loss.
    # Weighting changes the score scale. We calibrate probabilities on validation data later.
    loss_fn = nn.BCEWithLogitsLoss(pos_weight=weight)
    curves, results, test_scores = [], {}, {}

    for name in ("logistic", "gru"):
        # 2. Give each candidate a fresh model and optimizer.
        torch.manual_seed(42)
        model = create_model(name, **model_config).to(device)
        architecture = describe_model(model)
        print(f"\n{MODEL_NAMES[name]}: {architecture['trainable_parameters']:,} trainable parameters", flush=True)
        if name == "gru":
            print(GRU_DESCRIPTION, flush=True)
        for part in architecture["parts"]:
            unit_label = "unit" if part["units"] == 1 else "units"
            print(f"  {part['part']}: {part['units']} {unit_label}, {part['parameters']:,} parameters", flush=True)
        optimizer = torch.optim.AdamW(model.parameters(), lr=0.003 if name == "logistic" else 0.001,
                                      weight_decay=0.01)
        # Autocast can save memory and accelerate some GPU operations.
        # The switch lets you measure mixed precision on your own hardware.
        use_amp = device.type == "cuda" and args.amp
        scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
        epochs = args.logistic_epochs if name == "logistic" else args.gru_epochs
        best_ap, no_improvement, best_state = -1., 0, None
        start = time.perf_counter()
        gpu_path = RESULTS / f"gpu_{name}.csv"
        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats()
        with GPUMonitor(gpu_path, MODEL_NAMES[name], enabled=device.type == "cuda") as monitor:
            for epoch in range(1, epochs + 1):
                model.train()
                if device.type == "cuda":
                    torch.cuda.synchronize()
                beginning = time.perf_counter()
                total_loss = torch.zeros((), device=device)
                for batch_number, (sequence, summary, y) in enumerate(training_batches, start=1):
                    sequence, summary, y = (v.to(device) for v in (sequence, summary, y))
                    # PyTorch accumulates gradients. Clear the previous batch before the forward pass.
                    optimizer.zero_grad(set_to_none=True)
                    with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=use_amp):
                        # Compute one score per account.
                        logits = model(sequence, summary)
                        # Compare each score with the observed outcome: 0 for renewal, 1 for churn.
                        loss = loss_fn(logits, y)
                    # Backpropagation computes the contribution of each weight to the loss gradient.
                    scaler.scale(loss).backward()
                    scaler.unscale_(optimizer)
                    # Clip large gradients to stabilize recurrent training.
                    nn.utils.clip_grad_norm_(model.parameters(), 1.)
                    # Use the gradients to update the weights.
                    scaler.step(optimizer)
                    scaler.update()
                    total_loss += loss.detach() * len(y)
                    if name == "gru" and batch_number % max(len(training_batches) // 4, 1) == 0:
                        print(f"  {MODEL_NAMES[name]} · epoch {epoch}: batch {batch_number}/{len(training_batches)}", flush=True)
                if device.type == "cuda":
                    torch.cuda.synchronize()
                seconds = time.perf_counter() - beginning
                # 3. Evaluate ranking quality on validation data with the current weights.
                validation_logits, y_val = predict(model, validation, device)
                metrics_report = metrics(y_val, torch.sigmoid(validation_logits))
                curve = {"model": name, "model_name": MODEL_NAMES[name], "epoch": epoch, "training_loss": float(total_loss) / len(training_batches.dataset),
                         "validation_ap": metrics_report["pr_auc_ap"], "training_seconds": seconds,
                         "examples_per_second": len(training_batches.dataset) / seconds}
                curves.append(curve)
                print(f"{MODEL_NAMES[name]} | epoch {epoch:02d}/{epochs} | loss {curve['training_loss']:.4f} | "
                      f"Validation AP {metrics_report['pr_auc_ap']:.4f} | {seconds:.1f}s", flush=True)
                if metrics_report["pr_auc_ap"] > best_ap + 0.0001:
                    best_ap, no_improvement = metrics_report["pr_auc_ap"], 0
                    best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
                else:
                    no_improvement += 1
                if no_improvement >= 3:
                    print("Validation AP stopped improving. Restoring the best epoch.", flush=True)
                    break

        # 4. Restore the best epoch, calibrate on validation data and evaluate on the test set.
        model.load_state_dict(best_state)
        validation_logits, y_val = predict(model, validation, device)
        calibration_fit = fit_calibration(validation_logits, y_val)
        validation_probabilities = calibrate(validation_logits, calibration_fit)
        threshold = select_threshold(y_val, validation_probabilities)
        test_logits, test_y = predict(model, test, device)
        test_probabilities = calibrate(test_logits, calibration_fit)
        test_indices = base["examples"][base["split"]["test"]].cpu()
        result = {
            "full_name": MODEL_NAMES[name],
            "description": GRU_DESCRIPTION if name == "gru" else "Logistic Regression is a linear binary classifier with a sigmoid link.",
            "validation": metrics(y_val, validation_probabilities, threshold),
            "test": metrics(test_y, test_probabilities, threshold),
            "uncalibrated_test": metrics(test_y, torch.sigmoid(test_logits), threshold=0.5),
            "recall_at_volume": recall_at_volume(test_y, test_probabilities),
            "prioritization_by_date": top_by_date(test_y, test_probabilities, test_indices[:, 1]),
            "total_seconds": time.perf_counter() - start,
            "parameters": sum(p.numel() for p in model.parameters()),
            "architecture": architecture,
            "peak_memory_mib": torch.cuda.max_memory_allocated() / 1024**2 if device.type == "cuda" else None,
            "gpu": monitor.summary(), "epochs_run": epoch, "calibration": calibration_fit,
        }
        results[name] = result
        test_scores[name] = test_probabilities
        torch.save({"model": name, "full_name": MODEL_NAMES[name], "state": best_state, "configuration": model_config,
                    "calibration": calibration_fit, "threshold": threshold, "preprocessing": metadata}, MODELS / f"{name}.pt")
        with (RESULTS / f"test_predictions_{name}.csv").open("w", encoding="utf-8", newline="") as file:
            writer = csv.writer(file)
            writer.writerow(["model", "customer_id", "reference_day", "actual_churn_30d", "predicted_risk"])
            writer.writerows((MODEL_NAMES[name], f"C{account + 1:06d}", cutoff, target_label, f"{p:.6f}")
                               for (account, cutoff, target_label), p in zip(test_indices.tolist(), test_probabilities.tolist()))
        del model, optimizer
        if device.type == "cuda":
            torch.cuda.empty_cache()

    # 5. Check how much of the difference survives sampling noise and a fully solved baseline.
    # These test-set checks describe the comparison. They never influence model selection.
    accounts = test_indices[:, 0]
    reference = converged_baseline(base)
    comparison = {
        "gru_minus_logistic": bootstrap_ap_difference(test_y, test_scores["gru"], test_scores["logistic"], accounts),
        "converged_logistic": {group + "_ap": metrics(y, p)["pr_auc_ap"] for group, (p, y) in reference.items()},
        "gru_minus_converged_logistic": bootstrap_ap_difference(
            test_y, test_scores["gru"], reference["test"][0], accounts),
        "scope": "Intervals cover account sampling. They exclude variation between training seeds and calendar periods.",
    }

    # 6. Record the measured results regardless of which candidate wins.
    selected = max(results, key=lambda n: results[n]["validation"]["pr_auc_ap"])
    report = {
        "synthetic_data": True, "customers": base["customers"], "days": base["days"],
        "selection_criterion": "Highest validation average precision. The test set is reserved for evaluation.",
        "selected_model": selected, "models": results, "comparison": comparison,
        "selected_model_name": MODEL_NAMES[selected], "gru_definition": GRU_DESCRIPTION,
        "environment": {"python": platform.python_version(), "pytorch": torch.__version__,
                     "cuda": torch.version.cuda, "device": str(device),
                     "gpu": torch.cuda.get_device_name() if device.type == "cuda" else None,
                     "history_device": residency, "batch": args.batch, "mixed_precision": args.amp,
                     "cudnn_enabled": torch.backends.cudnn.enabled},
    }
    (RESULTS / "metrics.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    with (RESULTS / "training_history.csv").open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(curves[0]))
        writer.writeheader()
        writer.writerows(curves)
    print(f"Selected on validation data: {MODEL_NAMES[selected]}. Metrics saved to results/.", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=["cuda", "cpu"], default="cuda")
    parser.add_argument("--batch", type=int, default=4096)
    parser.add_argument("--hidden-size", type=int, default=128)
    parser.add_argument("--layers", type=int, default=2)
    parser.add_argument("--logistic-epochs", type=int, default=12)
    parser.add_argument("--gru-epochs", type=int, default=12)
    parser.add_argument("--data-on-cpu", action="store_true")
    parser.add_argument("--amp", action="store_true")
    train(parser.parse_args())
