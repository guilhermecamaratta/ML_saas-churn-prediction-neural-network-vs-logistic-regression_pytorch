"""Score accounts active on the final date and build the local dashboard."""

import argparse
import csv
import json
import time
from datetime import date, timedelta

import torch

from evaluation import calibrate
from configuration import MODELS, RESULTS, WINDOW, MODEL_NAMES
from data import prepare, summarize_window
from models import create_model
from report import build_dashboard


@torch.inference_mode()
def run(device="cuda", batch=4096):
    beginning = time.perf_counter()
    torch.set_num_threads(8)
    base = prepare()
    metrics_report = json.loads((RESULTS / "metrics.json").read_text(encoding="utf-8"))
    selected = metrics_report["selected_model"]
    cutoff = base["days"] - 1
    accounts = torch.where(base["cancellations"] > cutoff)[0]
    probabilities = {}
    thresholds = {}
    for name in ("logistic", "gru"):
        saved = torch.load(MODELS / f"{name}.pt", weights_only=True, map_location="cpu")
        if saved["preprocessing"]["signature"] != base["signature"]:
            raise ValueError("The model was trained on a different dataset. Retrain before scoring.")
        model = create_model(name, **saved["configuration"]).to(device).eval()
        model.load_state_dict(saved["state"])
        outputs = []
        for ids in accounts.split(batch):
            sequence = (base["history"][ids, cutoff - WINDOW + 1:cutoff + 1] - base["sequence_mean"]) / base["sequence_std"]
            summary = summarize_window(base["history"], base["profile"], base["tenures"], ids, cutoff)
            summary = (summary - base["summary_mean"]) / base["summary_std"]
            logits = model(sequence.to(device), summary.to(device))
            outputs.append(calibrate(logits, saved["calibration"]).cpu())
        probabilities[name] = torch.cat(outputs)
        thresholds[name] = saved["threshold"]
        del model

    reference = date.fromisoformat(base["start"]) + timedelta(days=cutoff)
    rows = []
    for position, account in enumerate(accounts.tolist()):
        latest = torch.expm1(base["history"][account, cutoff])
        days_inactive = int(round(float(latest[9])))
        never = bool(latest[10] > 0.5)
        actions = torch.expm1(base["history"][account, -30:, 2])
        users = base["history"][account, -30:, 0]
        active = int((users > 0).sum())
        signals = []
        if never:
            signals.append("no observed usage")
        elif days_inactive >= 14:
            signals.append("at least 14 days without usage")
        if actions[-7:].sum() < 0.5 * actions[-14:-7].sum():
            signals.append("core actions fell by more than 50% in the last week")
        risk = float(probabilities[selected][position])
        rows.append({
            "customer_id": f"C{account + 1:06d}", "reference_date": reference.isoformat(),
            "last_usage_date": "" if never else (reference - timedelta(days=days_inactive)).isoformat(),
            "days_since_last_use": "" if never else days_inactive, "never_used": int(never),
            "active_days_30d": active, "monthly_fee": round(float(base["monthly_fees"][account]), 2),
            "logistic_regression_risk": round(float(probabilities["logistic"][position]), 6),
            "neural_network_gru_risk": round(float(probabilities["gru"][position]), 6),
            "selected_model_id": selected,
            "selected_model": MODEL_NAMES[selected], "churn_risk_30d": round(risk, 6),
            "above_validation_threshold": int(risk >= thresholds[selected]),
            "observed_signals": "; ".join(signals) or "no descriptive flag",
        })
    rows.sort(key=lambda r: r["churn_risk_30d"], reverse=True)
    with (RESULTS / "current_predictions.csv").open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    build_dashboard(metrics_report, rows)
    (RESULTS / "prediction_time.json").write_text(json.dumps({
        "scored_accounts": len(rows), "seconds": time.perf_counter() - beginning,
        "evaluated_models": list(MODEL_NAMES.values()), "final_model": MODEL_NAMES[selected],
        "scope": "Includes loading the cache, verifying CSVs, scoring both models and generating the dashboard.",
    }, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"{len(rows):,} accounts scored on {reference}. CSV and dashboard ready.", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=["cuda", "cpu"], default="cuda")
    parser.add_argument("--batch", type=int, default=4096)
    args = parser.parse_args()
    run(args.device, args.batch)
