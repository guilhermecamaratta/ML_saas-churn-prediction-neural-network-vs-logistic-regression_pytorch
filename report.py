"""Build a standalone dashboard that opens in a browser without a server."""

import csv
import html
import json

from matplotlib.figure import Figure

from configuration import RESULTS, MODEL_NAMES, GRU_DESCRIPTION


def validation_chart(curves):
    # The validation curve can also be embedded directly in a README.
    figure = Figure(figsize=(10, 3.2), facecolor="#151f2e", layout="constrained")
    axis = figure.subplots()
    axis.set_facecolor("#151f2e")
    for name, color in (("gru", "#6de0bd"), ("logistic", "#78b8ff")):
        values = [c for c in curves if c["model"] == name]
        axis.plot([int(c["epoch"]) for c in values], [float(c["validation_ap"]) for c in values],
                  color=color, marker="o", linewidth=2, label=MODEL_NAMES[name])
    axis.set_xlabel("Epoch", color="#a4b3c7")
    axis.set_ylabel("Average precision (AP)", color="#a4b3c7")
    axis.set_title("GRU = Gated Recurrent Unit · Recurrent artificial neural network\n"
                   "Validation average precision by epoch · Vertical axis scaled to the observed range", color="#e6edf7", fontsize=10)
    axis.tick_params(colors="#a4b3c7")
    axis.grid(alpha=0.15)
    for border in axis.spines.values():
        border.set_color("#526174")
    axis.legend(facecolor="#151f2e", labelcolor="#e6edf7", edgecolor="#526174")
    figure.savefig(RESULTS / "validation_curve.svg")
    return '<img style="width:100%" src="validation_curve.svg" alt="Validation average precision by epoch with an adjusted vertical scale">'


def test_performance(metrics_report):
    """Keep threshold-dependent alert metrics separate from ranking and probability scores."""
    alert_rows, score_rows = [], []
    for name, result in metrics_report["models"].items():
        test = result["test"]
        seconds = result["total_seconds"]
        duration = f"{seconds:.1f} s" if seconds < 60 else f"{seconds / 60:.1f} min"
        matrix = test["confusion_matrix"]
        alerts = matrix["true_positive"] + matrix["false_positive"]
        renewals = matrix["true_negative"] + matrix["false_positive"]
        specificity = matrix["true_negative"] / renewals
        alert_rows.append(
            f"<tr><th scope='row'>{MODEL_NAMES[name]}</th><td>{test['threshold']:.2%}</td>"
            f"<td>{alerts:,}</td><td>{test['accuracy']:.2%}</td><td>{test['precision']:.2%}</td>"
            f"<td>{test['recall']:.2%}</td><td>{specificity:.2%}</td><td>{test['f1']:.4f}</td></tr>")
        score_rows.append(
            f"<tr><th scope='row'>{MODEL_NAMES[name]}</th><td>{test['pr_auc_ap']:.4f}</td>"
            f"<td>{test['roc_auc']:.4f}</td><td>{test['brier']:.5f}</td>"
            f"<td>{test['log_loss']:.5f}</td><td>{duration}</td></tr>")
    test = metrics_report["models"]["gru"]["test"]
    return f"""<h2>Performance on the test period</h2>
<p>Both models scored the same {test['samples']:,} account-date observations. Churn occurred in {test['churn_rate']:.2%} of cases.
Predicting renewal for every case would give {1 - test['churn_rate']:.2%} accuracy and 0% recall.</p>
<h3>Alerts at the validation-selected thresholds</h3>
<p class="muted">Precision counts cancellations among alerts. Recall counts alerts among actual cancellations. Each model can generate a different workload.</p>
<div class="scroll"><table><thead><tr><th>Model</th><th>Cutoff</th><th>Alerts</th><th>Accuracy</th><th>Precision</th><th>Recall</th><th>Specificity</th><th>F1</th></tr></thead><tbody>{''.join(alert_rows)}</tbody></table></div>
<h3>Ranking and probability quality</h3>
<p class="muted">Higher average precision and ROC AUC indicate better ranking. Lower Brier score and log loss indicate more accurate probabilities.</p>
<div class="scroll"><table><thead><tr><th>Model</th><th>Average precision</th><th>ROC AUC</th><th>Brier</th><th>Log loss</th><th>Training + evaluation</th></tr></thead><tbody>{''.join(score_rows)}</tbody></table></div>"""


def build_dashboard(metrics_report, predictions):
    with (RESULTS / "training_history.csv").open(encoding="utf-8", newline="") as file:
        curves = list(csv.DictReader(file))
    manifest = json.loads((RESULTS.parent / "data" / "manifest.json").read_text(encoding="utf-8"))
    content = '''<!doctype html><html lang="en"><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>SaaS Churn Lab · Experiment results</title>
<style>
:root{color-scheme:dark;font-family:Segoe UI,Arial,sans-serif;background:#101722;color:#e6edf7}
body{max-width:1120px;margin:0 auto;padding:42px 24px}small,.muted{color:#a4b3c7}
h1{font-size:38px;letter-spacing:-1.3px;margin:12px 0}h2{font-size:21px;margin-top:32px}
p{line-height:1.65;max-width:930px}.tag{color:#6de0bd;letter-spacing:2px;font-size:12px;font-weight:700}
.cards{display:grid;grid-template-columns:repeat(4,1fr);gap:14px;margin:28px 0}
.card{background:#192332;border:1px solid #2a384b;border-radius:12px;padding:20px}.card strong{display:block;font-size:26px;margin-top:9px}
table{width:100%;border-collapse:collapse;background:#151f2e}th,td{text-align:left;padding:12px;border-bottom:1px solid #2a384b;font-size:14px}th{color:#a4b3c7}
.scroll{overflow-x:auto}input{background:#192332;color:#fff;padding:12px;border:1px solid #526174;border-radius:7px;margin:8px 8px 12px 0}
svg{width:100%;background:#151f2e;border-radius:10px}svg text{fill:#a4b3c7;font-size:12px}
.note{border-left:3px solid #6de0bd;padding:8px 18px;background:#192332}a{color:#78b8ff}
@media(max-width:700px){.cards{grid-template-columns:repeat(2,1fr)}h1{font-size:30px}}
</style><div class="tag">PYTORCH · SYNTHETIC DATA · TIME-BASED CLASSIFICATION</div>
<h1>Which accounts might cancel in the next 30 days?</h1>
<p class="muted">We estimate cancellation risk from product activity, recency and account profiles using <strong>Logistic Regression</strong> and <strong>Artificial Neural Network (GRU)</strong>.</p>
<p class="muted">__GRU_DESCRIPTION__</p>
<div class="cards">__CARDS__</div>
<p class="note"><strong>Synthetic accounts and events.</strong> These results measure performance inside the simulation. Measuring retention impact requires a controlled experiment with real accounts.</p>
__TEST_PERFORMANCE__
<p class="muted">__COMPARISON__</p>
<h2>Validation performance by epoch</h2><p><span style="color:#6de0bd">● Artificial Neural Network (GRU)</span> &nbsp; <span style="color:#78b8ff">● Logistic Regression</span></p>__CURVE__
<h2>Accounts to review</h2><p class="muted">Latest reference date: __DATE__. The table shows the 300 highest risk scores. The CSV contains every active account. Observed signals describe recent activity and do not establish causes of churn.</p>
<label>Search accounts <input id="search" placeholder="e.g. C000123"></label>
<label>Minimum risk (%) <input id="risk" type="number" min="0" max="100" value="0"></label>
<div class="scroll"><table><thead><tr><th>Account</th><th>Risk</th><th>Days since use</th><th>Last usage</th><th>Monthly fee</th><th>Observed signals</th></tr></thead><tbody id="accounts"></tbody></table></div>
<p><a href="current_predictions.csv">Download predictions as CSV</a> · <a href="metrics.json">Full metrics</a> · <a href="training_history.csv">Training history</a></p>
<h2>NVIDIA GPU measurements</h2><p>__GPU__</p><p class="muted">Driver utilization was sampled once per second. Peak utilization is an instantaneous reading. The gpu_logistic.csv and gpu_gru.csv files contain the samples.</p>
<script>
const data=__DATA_ROWS__;
function render(){const search=document.getElementById('search').value.toLowerCase();const min=Number(document.getElementById('risk').value)/100;
const body=document.getElementById('accounts');body.replaceChildren();for(const r of data){if(!r.customer_id.toLowerCase().includes(search)||r.churn_risk_30d<min)continue;
const tr=document.createElement('tr');for(const value of [r.customer_id,(100*r.churn_risk_30d).toFixed(1)+'%',r.never_used?'Never used':r.days_since_last_use,r.last_usage_date||'—','BRL '+r.monthly_fee.toFixed(2),r.observed_signals]){const td=document.createElement('td');td.textContent=value;tr.appendChild(td);}body.appendChild(tr);}}
document.getElementById('search').addEventListener('input',render);document.getElementById('risk').addEventListener('input',render);render();
</script></html>'''
    cards = [("Distinct accounts", f"{metrics_report['customers']:,}"),
             ("Daily usage records", f"{manifest['usage_rows']:,}"),
             ("Active accounts scored", f"{len(predictions):,}"),
             ("Selected on validation", MODEL_NAMES[metrics_report["selected_model"]])]
    gpu = metrics_report["models"]["gru"]["gpu"]
    gpu_text = (f"{metrics_report['environment']['gpu']} · Measured peak: {gpu['peak_utilization_pct']}% · "
                 f"Sample mean: {gpu['mean_utilization_pct']:.1f}% · "
                 f"Peak temperature: {gpu['max_temperature_c']} °C") if gpu["samples"] and gpu["mean_utilization_pct"] is not None else "GPU telemetry is unavailable in this environment."
    difference = metrics_report["comparison"]["gru_minus_logistic"]
    comparison_text = (f"Test AP difference, GRU minus Logistic Regression: {difference['ap_difference']:+.4f} "
                       f"(95% CI {difference['ci95_low']:+.4f} to {difference['ci95_high']:+.4f}, resampling accounts).")
    replacements = {
        "__COMPARISON__": html.escape(comparison_text),
        "__CARDS__": "".join(f'<div class="card"><small>{a}</small><strong>{b}</strong></div>' for a, b in cards),
        "__TEST_PERFORMANCE__": test_performance(metrics_report), "__CURVE__": validation_chart(curves),
        "__DATE__": predictions[0]["reference_date"], "__GPU__": html.escape(gpu_text),
        "__GRU_DESCRIPTION__": html.escape(GRU_DESCRIPTION),
        "__DATA_ROWS__": json.dumps(predictions[:300], ensure_ascii=False).replace("<", "\\u003c"),
    }
    for key, value in replacements.items():
        content = content.replace(key, value)
    (RESULTS / "dashboard.html").write_text(content, encoding="utf-8")
