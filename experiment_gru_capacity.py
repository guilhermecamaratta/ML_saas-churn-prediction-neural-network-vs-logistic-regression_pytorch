"""Compare recurrent capacity using the original features and the same alert budget."""
import json
import time

import torch
from torch import nn

from configuration import MODELS, RESULTS, SEED
from data import ChurnWindows, prepare
from evaluation import calibrate, fit_calibration
from experiment_recall import BUDGET, counts, evaluate, operating_policies, paired_change, queue_mask
from models import create_model


DEST = RESULTS / "gru_capacity"
BATCH = 2048
MAX_EPOCHS = 18
PATIENCE = 4


def load_windows(base, split):
    """Construct each 90-day window once, reusing the project's preprocessing."""
    ids = base["split"][split]
    data = ChurnWindows(base, ids)
    # Only the training input is stored in half precision. Validation and test
    # inference use full float inputs, including when reproducing the saved GRU.
    dtype = torch.float16 if split == "train" else torch.float32
    windows = torch.empty((len(ids), len(data.days), data.history.size(-1)), device="cuda", dtype=dtype)
    for rows in torch.arange(len(ids)).split(BATCH):
        seq, _, _ = data.__getitems__(rows)
        windows[int(rows[0]):int(rows[-1]) + 1].copy_(seq)
    return windows, data.summaries.cuda(), data.examples[:, 2].float().cuda()


@torch.no_grad()
def predict(model, data):
    model.eval()
    seq, summary, _ = data
    return torch.cat([model(x, s).cpu() for x, s in zip(seq.split(BATCH), summary.split(BATCH))])


def fit(config, train, validation, val_meta):
    torch.manual_seed(SEED)
    model = create_model("gru", **config).cuda()
    seq, summary, y = train
    objective = nn.BCEWithLogitsLoss(pos_weight=(1-y).sum()/y.sum())
    opt = torch.optim.AdamW(model.parameters(), lr=.001, weight_decay=.01)
    scaler = torch.amp.GradScaler("cuda")
    rng = torch.Generator(device="cuda").manual_seed(SEED)
    best_caught, best_epoch = -1, 0
    history = []
    start = time.perf_counter()
    for epoch in range(1, MAX_EPOCHS + 1):
        model.train()
        total_loss = torch.zeros((), device="cuda")
        for ids in torch.randperm(len(y), device="cuda", generator=rng).split(BATCH):
            opt.zero_grad(set_to_none=True)
            with torch.autocast("cuda", dtype=torch.float16):
                loss = objective(model(seq[ids], summary[ids]), y[ids])
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            nn.utils.clip_grad_norm_(model.parameters(), 1.)
            scaler.step(opt)
            scaler.update()
            total_loss += loss.detach() * len(ids)
        logits = predict(model, validation)
        if not torch.isfinite(logits).all() or not torch.isfinite(total_loss):
            raise ValueError("Non-finite training or validation result.")
        queue = queue_mask(logits, val_meta[:, 1], val_meta[:, 0], BUDGET)
        point = counts(val_meta[:, 2], queue)
        history.append({"epoch": epoch, "weighted_training_loss": float(total_loss / len(y)), **point})
        print(f"{config['layers']}x{config['hidden_size']} epoch {epoch}: "
              f"validation recall {point['recall']:.4%}, {point['caught']} detected", flush=True)
        if point["caught"] > best_caught:
            best_caught, best_epoch = point["caught"], epoch
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        if epoch - best_epoch >= PATIENCE:
            break
    return best_state, {"history": history, "selected_epoch": best_epoch,
                        "training_and_validation_seconds": time.perf_counter() - start}


def main():
    if not torch.cuda.is_available():
        raise RuntimeError("This experiment requires CUDA.")
    torch.set_num_threads(6)
    torch.set_float32_matmul_precision("high")
    base = prepare()
    original = torch.load(MODELS / "gru.pt", weights_only=True, map_location="cpu")
    if original["preprocessing"]["signature"] != base["signature"]:
        raise ValueError("Checkpoint and data signatures differ.")
    DEST.mkdir(parents=True, exist_ok=True)
    train, val = (load_windows(base, group) for group in ("train", "validation"))
    vm = base["examples"][base["split"]["validation"]]
    report = {"signature": base["signature"], "train_rows": len(train[2]), "seed": SEED,
              "batch": BATCH, "max_epochs": MAX_EPOCHS, "patience": PATIENCE,
              "budget_per_date": BUDGET, "models": {}}
    fitted = {}
    for name, width, depth in (("published", 128, 2), ("control", 128, 2), ("larger", 192, 3)):
        config = dict(original["configuration"], hidden_size=width, layers=depth)
        if name == "published":
            config, state, details = original["configuration"], original["state"], {}
        else:
            state, details = fit(config, train, val, vm)
        model = create_model("gru", **config).cuda()
        model.load_state_dict(state)
        logits = predict(model, val)
        calibration = original["calibration"] if name == "published" else fit_calibration(logits, vm[:, 2])
        p = calibrate(logits, calibration)
        policies = operating_policies(vm[:, 2], p)
        stats, _ = evaluate(vm[:, 2], p, vm[:, 1], vm[:, 0], policies)
        report["models"][name] = dict(details, config=config, parameters=sum(w.numel() for w in model.parameters()),
                                      validation=stats, policies=policies)
        fitted[name] = model, calibration
        if name != "published":
            torch.save({"model": "gru", "state": state, "configuration": config, "calibration": calibration,
                        "preprocessing": original["preprocessing"], "policies": policies}, DEST / f"{name}.pt")
    del train, val
    # Freeze the validation choice before examining either test date.
    report["selected_on_validation"] = max(fitted, key=lambda k: report["models"][k]["validation"]["daily_top_20pct"]["caught"])
    test = load_windows(base, "test")
    tm = base["examples"][base["split"]["test"]]
    queues = {}
    for name, (model, calibration) in fitted.items():
        entry = report["models"][name]
        p = calibrate(predict(model, test), calibration)
        entry["test"], queues[name] = evaluate(tm[:, 2], p, tm[:, 1], tm[:, 0], entry["policies"])
        entry["test_by_reference_day"] = {}
        for day in tm[:, 1].unique().tolist():
            mask = tm[:, 1] == day
            entry["test_by_reference_day"][day] = counts(tm[mask, 2], queues[name][mask])
    report["paired_test_changes"] = {k: paired_change(tm[:, 2], tm[:, 0], queues["larger"], queues[k])
                                     for k in ("control", "published")}
    path = DEST / "metrics.json"
    path.write_text(json.dumps(report, indent=2, allow_nan=False), encoding="utf-8")
    print(path, flush=True)


if __name__ == "__main__":
    main()
