"""Export a small public sample and the measured experiment reports."""

import csv
import json
import shutil
from datetime import date, timedelta
from itertools import islice

from configuration import DATA, RESULTS, ROOT, MODEL_NAMES, GRU_DESCRIPTION


def comparison_chart(metrics_report, destination):
    """Show how test recall translates into the number of cancellations flagged."""
    from matplotlib.figure import Figure
    from matplotlib.ticker import FuncFormatter, MaxNLocator

    def integer_label(number, _=None):
        return f"{number:,.0f}"

    def decimal(number, places):
        return f"{number:.{places}f}"

    # X counts actual cancellations. Y counts how many received an alert.
    # The slope comes directly from the confusion matrix: recall = TP / (TP + FN).
    models = metrics_report["models"]
    names = ("gru", "logistic")
    counts = []
    for name in names:
        matrix = models[name]["test"]["confusion_matrix"]
        detected = matrix["true_positive"]
        counts.append((detected + matrix["false_negative"], detected))
    total = counts[0][0]
    if total == 0 or total != counts[1][0]:
        raise ValueError("Both models must have the same positive number of actual test cancellations.")

    background, light, muted = "#101D30", "#F3F6FC", "#B9C9DF"
    figure = Figure(figsize=(12, 7), facecolor=background)
    figure.text(.055, .91, MODEL_NAMES["gru"], fontsize=31, weight="bold", color=light)
    figure.text(.056, .84, "How many cancellations does it flag compared with Logistic Regression?",
                fontsize=16, color=muted)

    axis = figure.add_axes([.12, .22, .51, .49], facecolor=background)
    axis.set(xlim=(0, total * 1.025), ylim=(0, max(1, max(v for _, v in counts)) * 1.10))
    axis.set_xlabel("X  ·  Actual cancellations", color=light, labelpad=10, fontsize=13)
    axis.set_ylabel("Y  ·  Cancellations flagged", color=light, labelpad=10, fontsize=13)
    for coordinate in (axis.xaxis, axis.yaxis):
        coordinate.set_major_locator(MaxNLocator(nbins=5, integer=True))
        coordinate.set_major_formatter(FuncFormatter(integer_label))
    axis.tick_params(colors=muted, labelsize=11)
    axis.spines[["top", "right"]].set_visible(False)
    for side in ("left", "bottom"):
        axis.spines[side].set_color(muted)
    axis.set_axisbelow(True)
    axis.grid(color="#304259", linewidth=.7)
    axis.axvline(total, color="#718298", linewidth=1, linestyle=":")

    for i, (name, (_, tp), color, style) in enumerate(zip(
        names, counts, ("#67E9C0", "#88BDFF"), ("-", "--")
    )):
        recall = tp / total
        # Each line assumes constant recall at other volumes. The endpoint marks
        # the actual count for that model on the full test set.
        axis.plot([0, total], [0, tp], color=color, linestyle=style, linewidth=3)
        axis.scatter(total, tp, s=65, color=color, edgecolor=background, zorder=3)
        y = .686 - i * .252
        figure.text(.663, y, MODEL_NAMES[name], color=color, fontsize=15, weight="bold")
        figure.text(.663, y-.071, f"y ≈ {decimal(recall, 4)} x", fontsize=22, color=light)
        figure.text(.663, y-.123, f"Recall: {decimal(recall*100, 2)}%", color=muted, fontsize=13)
        figure.text(.663, y-.160, f"{integer_label(tp)} of {integer_label(total)} in the test", color=muted, fontsize=13)
        matrix = models[name]["test"]["confusion_matrix"]
        alerts = matrix["true_positive"] + matrix["false_positive"]
        figure.text(.663, y-.197, f"{integer_label(alerts)} alerts raised", color=muted, fontsize=13)

    figure.text(.055, .092, "Reading the chart", color=light, fontsize=14, weight="bold")
    figure.text(.245, .092, "Slopes show recall at each model's own alert threshold. More alerts raise recall.",
                color=muted, fontsize=12)
    # The same number of alerts for both models gives a like-for-like comparison.
    same = [next(r for r in models[name]["recall_at_volume"] if r["share_of_samples"] == 0.20) for name in names]
    figure.text(.245, .060, f"With the same {integer_label(same[0]['alerts'])} alerts each, recall is "
                f"{decimal(same[0]['recall']*100, 2)}% (GRU) and {decimal(same[1]['recall']*100, 2)}% (Logistic Regression).",
                color=light, fontsize=12)
    figure.text(.055, .022, "Synthetic accounts   /   30-day churn   /   Alert thresholds selected on validation data",
                color=muted, fontsize=11)
    destination.parent.mkdir(exist_ok=True)
    figure.savefig(destination, dpi=150, facecolor=background)


def interval(result):
    return f"{result['ap_difference']:+.4f} (95% CI {result['ci95_low']:+.4f} to {result['ci95_high']:+.4f})"


def comparison_verdict(result):
    if result["ci95_low"] > 0:
        return "The interval stays above zero, so the GRU's advantage exceeds account-sampling noise."
    if result["ci95_high"] < 0:
        return "The interval stays below zero, so Logistic Regression ranked better beyond account-sampling noise."
    return "The interval includes zero, so this test does not separate the two models."


def export():
    destination = ROOT / "examples"
    destination.mkdir(exist_ok=True)
    selected_ids = {f"C{i:06d}" for i in range(1, 21)}
    for name in ("customers.csv", "daily_usage.csv", "subscriptions.csv"):
        with (DATA / name).open(encoding="utf-8", newline="") as source:
            reader = csv.reader(source)
            with (destination / name).open("w", encoding="utf-8", newline="") as output:
                writer = csv.writer(output)
                writer.writerow(next(reader))
                for row in reader:
                    if row[0] in selected_ids:
                        writer.writerow(row)
                    elif name == "daily_usage.csv":
                        # Usage is sorted by account. Stop as soon as the first 20 accounts have been copied.
                        break
    manifest = json.loads((DATA / "manifest.json").read_text(encoding="utf-8"))
    (destination / "README.md").write_text(
        "# Small synthetic sample\n\n"
        "These CSVs contain the first 20 synthetic accounts from the full experiment. "
        "They demonstrate the input schemas and are not the training dataset. "
        f"Run the generator to reproduce all {manifest['customers']:,} accounts.\n",
        encoding="utf-8",
    )
    if not (RESULTS / "metrics.json").exists():
        return
    metrics_report = json.loads((RESULTS / "metrics.json").read_text(encoding="utf-8"))
    comparison_chart(metrics_report, ROOT / "assets" / "model-comparison.png")
    comparison = metrics_report["comparison"]
    rows = [
        "# Measured experiment\n", "All observations below come from the local execution, not target scores.\n",
        "Models: **Logistic Regression** and **Artificial Neural Network (GRU)**. "
        "GRU stands for Gated Recurrent Unit, a recurrent artificial neural network architecture.\n",
        f"- Distinct synthetic accounts: **{manifest['customers']:,}**.",
        f"- Observed account-days in CSV: **{manifest['usage_rows']:,}**.",
        f"- Selected using validation AP: **{MODEL_NAMES[metrics_report['selected_model']]}**.",
        f"- GPU: {metrics_report['environment']['gpu'] or 'not used'}.",
        f"- PyTorch: {metrics_report['environment']['pytorch']}; CUDA: {metrics_report['environment']['cuda'] or 'not available'}.",
        f"- cuDNN enabled: {metrics_report['environment']['cudnn_enabled']}.\n",
        "| Model | Validation AP | Test AP | Test ROC AUC | Test Brier | Total seconds |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for name, result in metrics_report["models"].items():
        t, v = result["test"], result["validation"]
        rows.append(f"| {MODEL_NAMES[name]} | {v['pr_auc_ap']:.4f} | {t['pr_auc_ap']:.4f} | {t['roc_auc']:.4f} | "
                      f"{t['brier']:.4f} | {result['total_seconds']:.1f} |")
    gpu = metrics_report["models"]["gru"]["gpu"]
    telemetry = ("GPU telemetry is unavailable for this run." if gpu["mean_utilization_pct"] is None else
                 f"GPU telemetry: peak {gpu['peak_utilization_pct']}%; sampled mean {gpu['mean_utilization_pct']:.1f}%.")
    rows += ["", "## Is the difference larger than the noise?", "",
               f"- GRU minus Logistic Regression, test AP: **{interval(comparison['gru_minus_logistic'])}**.",
               f"- GRU minus Logistic Regression solved to convergence: **{interval(comparison['gru_minus_converged_logistic'])}**.",
               "", "Intervals resample whole accounts. They exclude variation between training seeds and calendar periods.",
               "", "## Runtime", "", f"Artificial Neural Network (GRU) — {telemetry}",
               "", "The peak is not a claim of sustained utilization or theoretical peak performance. "
               "Metrics reflect the simulator and do not establish real-world SaaS performance or retention uplift."]
    if (RESULTS / "benchmark.json").exists():
        benchmark = json.loads((RESULTS / "benchmark.json").read_text(encoding="utf-8"))
        rows += ["", "## Same-batch CPU/GPU benchmark", "",
                   f"Measured GPU speedup: {benchmark['gpu_speedup']:.1f}×." if "gpu_speedup" in benchmark else "CPU not compared.",
                   "Excludes CSV parsing, simulation and evaluation; includes forward/backward and optimizer steps."]
        shutil.copyfile(RESULTS / "benchmark.json", destination / "benchmark.json")
    (ROOT / "EXPERIMENT.md").write_text("\n".join(rows) + "\n", encoding="utf-8")
    # Explain the measured run with the same data used by the dashboard.
    selected = metrics_report["selected_model"]
    model = metrics_report["models"][selected]
    test = model["test"]
    splits = json.loads((RESULTS / "temporal_split.json").read_text(encoding="utf-8"))
    explanation = [
        "# Understanding the results", "",
        f"The dataset contains {manifest['customers']:,} synthetic business accounts and "
        f"{manifest['usage_rows']:,} daily records. Each example uses 90 days of history "
        "at a reference date to predict cancellation over the following 30 days.", "",
        "| Period | Account-date examples | Observed churn |", "|---|---:|---:|",
    ]
    for split_name, stats in splits.items():
        explanation.append(f"| {split_name.title()} | {stats['samples']:,} | {stats['churn']:.2%} |")

    explanation += [
        "", "## Reading the scores", "",
        f"**{MODEL_NAMES[selected]}** had the highest validation average precision (AP). "
        f"On the later test period its AP was {test['pr_auc_ap']:.4f}. A constant-risk score "
        f"would have AP equal to the churn rate, {test['churn_rate']:.2%}. AP measures ranking quality.",
        "", f"A 10% risk is about {0.1 / test['churn_rate']:.1f} times this test period's average risk.",
        "", f"At the validation-selected threshold of {test['threshold']:.3f}, the model flagged "
        f"{test['recall']:.2%} of actual cancellations (recall). Among the alerts, "
        f"{test['precision']:.2%} were followed by cancellation (precision).",
        "", f"Accuracy was {test['accuracy']:.2%}. Always predicting renewal would achieve "
        f"{1 - test['churn_rate']:.2%} because churn is rare.",
        "", f"After calibration the mean predicted risk was {test['mean_predicted_risk']:.2%}, compared with "
        f"{test['churn_rate']:.2%} observed churn.",
        "", f"The Brier score fell from {model['uncalibrated_test']['brier']:.5f} "
        f"to {test['brier']:.5f} after calibration. Most of that drop undoes the class weighting used in training. "
        f"Giving every account the average risk would score {test['constant_risk_brier']:.5f}, so the model reduces "
        f"squared probability error by {1 - test['brier'] / test['constant_risk_brier']:.1%} relative to that reference.",
        "", "## If the team could review 100 accounts per date", "",
        "| Reference date | Cancellations in the top 100 | Precision | Lift |", "|---|---:|---:|---:|",
    ]
    for row in model["prioritization_by_date"]:
        reference = date.fromisoformat(manifest["start"]) + timedelta(days=row["reference_day"])
        explanation.append(f"| {reference} | {row['cancellations_found']} | "
                           f"{row['precision_top100']:.1%} | {row['lift_top100']:.2f}× |")
    with (RESULTS / "training_history.csv").open(encoding="utf-8", newline="") as file:
        epoch_seconds = [float(r["training_seconds"]) for r in csv.DictReader(file) if r["model"] == "gru"]
    neural, baseline = (metrics_report["models"][name] for name in ("gru", "logistic"))
    cost_ratio = neural["total_seconds"] / baseline["total_seconds"]
    baseline_volume = metrics_report["models"]["logistic"]["recall_at_volume"]
    neural_volume = metrics_report["models"]["gru"]["recall_at_volume"]
    explanation += [
        "", "Lift compares the cancellation rate among the flagged accounts with the rate for that date. "
        "With so few cancellations in each top 100, differences between dates can be chance. "
        "Estimating the effect of a retention offer would require a controlled intervention.",
        "", "## Comparing models at the same number of alerts", "",
        "Each model has its own threshold, so one can raise more alerts and gain recall that way. "
        "Fixing the number of alerts removes that effect.", "",
        "| Alerts | GRU recall | Logistic Regression recall |", "|---:|---:|---:|",
        *[f"| {g['alerts']:,} ({g['share_of_samples']:.0%}) | {g['recall']:.2%} | {b['recall']:.2%} |"
          for g, b in zip(neural_volume, baseline_volume)],
        "", "## What did the extra complexity buy?", "",
        f"The Artificial Neural Network (GRU) changed test AP by {interval(comparison['gru_minus_logistic'])} relative to "
        f"Logistic Regression and took {cost_ratio:.0f} times as long to train and evaluate. "
        + comparison_verdict(comparison["gru_minus_logistic"]),
        "", f"GRU epochs took from {min(epoch_seconds):.0f} to {max(epoch_seconds):.0f} seconds in this run. "
        "Laptop power limits change the GPU clock, so treat the time ratio as specific to this machine.",
        "", "The baseline stops when validation AP stalls. As a check, the same regression solved to convergence "
        f"without class weights reached a test AP of {comparison['converged_logistic']['test_ap']:.4f}. "
        f"Against it, the GRU's difference is {interval(comparison['gru_minus_converged_logistic'])}. "
        + comparison_verdict(comparison["gru_minus_converged_logistic"]),
        "", "The intervals resample whole accounts because the same account appears on several dates. "
        "They cover one training seed, one validation date and two test dates from one simulated experiment.",
        "", f"The neural network has **{neural['parameters']:,} trainable parameters**. "
        "The default configuration has two recurrent layers of 128 units, a 128-neuron dense layer "
        "and a single output. See [the walkthrough](PROJECT_WALKTHROUGH.md) for the arithmetic.",
    ]
    if gpu["mean_utilization_pct"] is not None:
        explanation.append(f"The GPU reached {gpu['peak_utilization_pct']}% utilization and averaged "
                           f"{gpu['mean_utilization_pct']:.1f}% across driver samples during the neural run.")
    (ROOT / "RESULTS_EXPLAINED.md").write_text("\n".join(explanation) + "\n", encoding="utf-8")
    shutil.copyfile(RESULTS / "metrics.json", destination / "metrics.json")
    shutil.copyfile(RESULTS / "training_history.csv", destination / "training_history.csv")
    shutil.copyfile(RESULTS / "validation_curve.svg", destination / "validation_curve.svg")
    with (RESULTS / "current_predictions.csv").open(encoding="utf-8", newline="") as source:
        reader = csv.reader(source)
        with (destination / "current_predictions.csv").open("w", encoding="utf-8", newline="") as output:
            writer = csv.writer(output)
            writer.writerow(next(reader))
            writer.writerows(islice(reader, 300))
    dashboard = (RESULTS / "dashboard.html").read_text(encoding="utf-8")
    dashboard = dashboard.replace("The CSV contains every active account.",
                           "The public CSV contains the 300 accounts shown here.")
    # The driver samples stay in the local results folder.
    dashboard = dashboard.replace(" The gpu_logistic.csv and gpu_gru.csv files contain the samples.", "")
    (destination / "dashboard.html").write_text(dashboard, encoding="utf-8")


if __name__ == "__main__":
    export()
