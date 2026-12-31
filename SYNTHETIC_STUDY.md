# SaaS Churn Lab — PyTorch

Predict whether a paying B2B SaaS account will end its subscription without renewal within the next 30 days, using its previous 90 days of activity.

<a id="watch-the-artificial-neural-network-process-an-account"></a>

![Artificial Neural Network (GRU): 90 daily steps, recurrent memory, reset and update gates, 58 account indicators and churn risk](assets/gru-network-unrolled.gif)

This project uses **120,000 distinct synthetic accounts**. The authoritative datasets are **UTF-8 CSV files**. The models, training loop and numerical evaluation use PyTorch.

**[Download the full dataset (ZIP)](https://github.com/guilhermecamaratta/ML_saas-churn-prediction-neural-network-vs-logistic-regression_pytorch/releases/download/dataset-v1.0/saas-churn-dataset-v1.0.zip)** to explore all 35,436,944 daily activity records. Extract the ZIP in the project root so the CSVs and manifest sit inside `data/`. With the default settings, `python run.py` reuses the downloaded data. For a quick preview, open the [20-account sample](examples/daily_usage.csv).

**[Open the interactive churn dashboard](https://guilhermecamaratta.github.io/ML_saas-churn-prediction-neural-network-vs-logistic-regression_pytorch/examples/dashboard.html)** to compare model performance and filter the 300 highest-risk synthetic accounts.

## Model performance report

**The GRU found more cancellations. Logistic Regression produced fewer false alarms and higher accuracy.** The test covered 159,612 account-date observations across two later dates. Of those observations, 6,520 (4.08%) were followed by cancellation within 30 days. Both models saw the same test cases. Model selection, probability calibration and alert thresholds used an earlier validation period.

### How well did each model predict churn?

| Test metric | Logistic Regression | Neural Network (GRU) | How to read it |
| --- | ---: | ---: | --- |
| Accuracy | 82.43% | 79.22% | Share of all cases classified correctly |
| Precision | 8.71% | 8.78% | Share of alerts followed by cancellation |
| Recall (sensitivity) | 34.82% | 43.54% | Share of actual cancellations that received an alert |
| Specificity | 84.45% | 80.74% | Share of continuing subscriptions correctly left unflagged |
| F1 score | 0.1393 | 0.1462 | Harmonic mean of precision and recall, higher is better |
| Average precision (AP) | 0.0781 | 0.0806 | Rewards ranking actual cancellations near the top, higher is better |
| ROC AUC | 0.6973 | 0.7030 | Probability of ranking a cancellation above a renewal, counting ties at half credit |
| Brier score | 0.03843 | 0.03836 | Mean squared probability error, lower is better |
| Log loss | 0.16108 | 0.16039 | Penalizes confident errors especially heavily, lower is better |

**Why accuracy needs context.** Predicting renewal for everyone would score **95.92% accuracy** and find **zero cancellations**. Both models concentrate risk: about 9 in every 100 alerts were followed by churn, compared with about 4 in every 100 test cases overall. For probability quality, assigning everyone the observed test churn rate would give a Brier score of 0.03918. Both models improved slightly on that reference.

### What would a retention team see?

| At each model's validation-selected cutoff | Logistic Regression | Neural Network (GRU) |
| --- | ---: | ---: |
| Alert threshold (predicted 30-day risk) | 7.25% | 7.27% |
| Total alerts | 26,069 | 32,329 |
| Cancellations flagged (true positives) | 2,270 | 2,839 |
| Continuing subscriptions flagged (false positives) | 23,799 | 29,490 |
| Cancellations missed (false negatives) | 4,250 | 3,681 |
| Continuing subscriptions left unflagged (true negatives) | 129,293 | 123,602 |

The GRU identified **569 more cancellations** and issued **5,691 more false alarms**. Holding workload fixed makes the ranking comparison more useful. Among the **31,922 highest-risk cases** from each model, the GRU found **2,808** cancellations (43.07% recall) and Logistic Regression found **2,686** (41.20%).

For a smaller team reviewing **100 accounts per date**, precision@100 was **10% vs. 11%** on October 27 and **14% vs. 17%** on November 26, 2025 (Logistic Regression vs. GRU). These counts measure who later cancelled. Measuring cancellations prevented by outreach would require an intervention study.

**How strong is the evidence?** The GRU was selected by validation AP. Its test AP lead over the original logistic baseline was **+0.0025** (95% interval **+0.0007 to +0.0042**, resampling whole accounts). Against a logistic model trained to convergence without class weights, the lead fell to **+0.0010** (interval **−0.0006 to +0.0026**), leaving the ranking difference uncertain. Training and evaluation took **2.1 seconds** for the original Logistic Regression and **8.8 minutes** for the GRU on the same machine. These results describe one synthetic experiment.

[Full test metrics and confusion matrices](examples/metrics.json) · [Threshold and workload analysis](RESULTS_EXPLAINED.md) · [Recall comparison chart](assets/model-comparison.png)

## How to read the GRU animation

The **Artificial Neural Network (GRU)** in [models.py](models.py) uses **Gated Recurrent Units** to read an account's daily activity. Follow the columns from daily usage to the calibrated 30-day cancellation risk. Each circle in the two GRU columns stands for one sampled memory unit. Its brightness shows the magnitude of its actual hidden state for the day on screen. The loop around each GRU layer carries its memory into the next day, where every unit reads the previous state of the whole layer. The lower panels show the same network unrolled over 90 days and the reset and update gates inside a GRU layer. After day 90, the final 128 memory values are concatenated with 58 account indicators, and the dense layer reads all 186. The two GRU layers and the prediction head share a total of **177,281 trainable parameters**.

The animation follows a forward prediction for one synthetic account. The lines and pulses illustrate connections and signal flow. **Logistic Regression** is the separate baseline used for comparison. [Static poster](assets/gru-network.png) · [Animation metadata](assets/gru-network.json). Regenerate with `python 6_animate_network.py` from the project environment.

## Why two models?

- **Logistic Regression:** a reference classifier with 58 account-level indicators, implemented with `nn.Linear` and `BCEWithLogitsLoss`.
- **Artificial Neural Network (GRU):** the same indicators plus the ordered daily activity sequence, using `nn.GRU`. **GRU means Gated Recurrent Unit**, a recurrent artificial neural network architecture.

They are separate candidates, not an ensemble. The highest validation average precision selects the model used for final local scoring. A more complex model is allowed to lose. The GRU also has a nonlinear prediction head, so a performance difference cannot be attributed solely to temporal memory.

## Artificial Neural Network (GRU) compared with Logistic Regression

![Validation average precision by training epoch. The Artificial Neural Network (GRU) peaks at 0.0851 in epoch 9. Logistic Regression peaks at 0.0815 in epoch 1.](examples/validation_curve.svg)

Each dot shows **average precision (AP)** after one training epoch. Higher AP means the model tends to rank accounts that later cancel closer to the top of the risk list. The **Artificial Neural Network (GRU)** reached **0.0851** at epoch 9. **Logistic Regression** peaked at **0.0815** at epoch 1 and stopped after three epochs without improvement. The vertical axis is zoomed in to show this small difference. [Training history](examples/training_history.csv)

## Features

Plan, business segment, seats, monthly subscription value, tenure, active users, sessions, core actions, minutes of use, adopted features, integrations, opened and resolved support tickets, payment failures, **days since last activity**, and an explicit never-used flag. Daily features are transformed with `log1p`; account indicators include last observed values, 7/30/90-day means, weekly changes, and the fraction of active days in the last month.

The latest-use signal is one input among many. It does not define the target. Hidden simulator variables are excluded from the datasets and model inputs.

## Run on Windows + NVIDIA

Validated environment details and measured results are recorded under `results/` after execution. CUDA dependencies are isolated in `.venv`; the global Python environment is not changed.

Run these commands in PowerShell from the project folder:

```powershell
.\setup_environment.ps1
.\.venv\Scripts\python.exe run.py
.\.venv\Scripts\python.exe 5_benchmark_gpu.py
```

If PowerShell script execution is restricted, install without changing that policy:

```powershell
uv venv .venv
uv pip install --python .venv\Scripts\python.exe --index-strategy unsafe-best-match -r requirements.txt
.\.venv\Scripts\python.exe run.py
```

The full experiment generates tens of millions of daily CSV records and can take several minutes or longer. Each numbered step can also run independently. A matching dataset is reused; a conflicting generator configuration is rejected instead of overwriting existing CSVs. Use a separate project copy for a smaller experiment, e.g. `run.py --customers 5000`.

1. `1_generate_data.py` — vectorized PyTorch simulation; export customer, activity and subscription CSVs.
2. `2_prepare_data.py` — read and hash-check the CSVs; build historical windows and temporal splits.
3. `3_train_models.py` — train both candidates; fit probability calibration and select a threshold using validation data.
4. `4_predict_churn.py` — score active accounts at the dataset's final date; export predictions and a standalone HTML dashboard.
5. `5_benchmark_gpu.py` — compare CPU and GPU training throughput on the same resident batch of observed windows.

`--batch`, `--hidden-size`, `--layers` and epoch arguments expose the main training choices. `--data-on-cpu` keeps history in system RAM. `--amp` is an explicit experimental switch; the default training uses float32, with supported TF32 paths enabled. No power limits or GPU settings are changed.

The measured full run uses batches of 4,096 on the 8 GB NVIDIA GPU. Reduce `--batch` on devices with less available memory. Batch-size tuning was based on hardware throughput, not test-set scores.

On the tested Windows / Python 3.15 environment, the cuDNN GRU path completed forward/backward but crashed during process shutdown. `models.py` therefore disables cuDNN on that specific platform/runtime combination. `nn.GRU` still runs on CUDA through PyTorch's native implementation; the recorded benchmark measures that actual path. Normal process exit was verified.

## Data and outputs

| File | Contents |
|---|---|
| `data/customers.csv` | One row per account; synthetic identifiers, plan, segment, seats, price and registration date |
| `data/daily_usage.csv` | One row per observed account-day, through subscription termination |
| `data/subscriptions.csv` | Subscription start and actual termination events; used to build labels |
| `data/samples.csv` | Reference date, label horizon, temporal split, label and recency |
| `data/manifest.json` | Exact account/row counts, sizes, generation seed and SHA-256 hashes |
| `results/current_predictions.csv` | Risk scores for all accounts active on the final dataset date |
| `results/dashboard.html` | Local interactive summary and top 300 accounts |
| `results/metrics.json` | Validation/test metrics, confusion matrices, model comparison with confidence intervals, recall at equal alert volume, per-date top-100 precision and lift |
| `results/training_history.csv` | Epoch loss, validation AP, training duration and throughput |
| `results/gpu_*.csv` | Real driver samples during training |
| `models/*.pt` | Model state, calibration, threshold and training preprocessing metadata |
| `cache/tensors.pt` | Rebuildable local tensor cache; CSVs remain the source of truth |

See [DATA_DICTIONARY.md](DATA_DICTIONARY.md) for the schema, [RUN_GUIDE.md](RUN_GUIDE.md) for execution, and **[PROJECT_WALKTHROUGH.md](PROJECT_WALKTHROUGH.md)** for a beginner-friendly explanation of every modelling stage and how to interpret results.

## Evaluation design

Only accounts still active at each reference date are scored. Labels are positive exactly when termination occurs in `(reference_date, reference_date + 30 days]`. A complete future horizon is required. The daily CSV contains the full simulated year, but each feature window ends at its own reference date.

Training label windows finish before validation feature cutoff dates begin. Validation label windows similarly finish before the test cutoff dates begin. Preprocessing statistics use training-period observations only. Account identifiers and termination dates are never model inputs. Accounts may appear at multiple dates: this evaluates future risk for an existing customer base, not generalization to entirely unseen companies. Repeated observations are correlated, so the reported confidence intervals resample whole accounts. The calendar provides four training dates, one validation date and two test dates; the intervals do not cover variation between periods or training seeds.

Reported PR metric is **average precision (AP)**, with ties grouped. We also report ROC AUC, Brier score, log loss, precision, recall, F1 and per-date top-100 prioritization. Weighted training loss addresses class imbalance; a positive affine logit calibration is fitted on validation data. Threshold selection tries every distinct validation score and maximizes F1, not a claimed business profit objective. Calibration is assessed on untouched future test observations by comparing the mean predicted risk with observed churn and the Brier score with a constant-risk reference. Because each model has its own threshold, recall is also reported at equal alert volumes.

The dashboard's descriptive usage flags are **not causal explanations or feature attributions**. Monthly revenue is context, not a claim of revenue saved. High risk does not establish that a retention intervention will work; measuring its causal effect requires a controlled experiment.

## Validation

```powershell
.\.venv\Scripts\python.exe -m unittest discover -s tests -p 'test_*.py' -v
.\.venv\Scripts\python.exe tests\audit_dataset.py
```

Tests cover tied and perfect prediction metrics, temporal window boundaries, invariance to future activity, gradient flow, monotonic and converged calibration, F1 threshold search, paired account resampling, and cache invalidation when the window settings change. The full-data audit verifies horizon labels, partition boundaries, account eligibility and recency consistency.

## Limitations and publication

**All accounts and behaviours are synthetic.** Results demonstrate learning in the documented simulation, not validated performance on a real SaaS. The generator includes lower weekend activity, weekly-use accounts, dissatisfaction shocks, support/payment effects and stochastic cancellations. It is not an empirically fitted customer simulator.

The full synthetic dataset is distributed as a versioned release. Its manifest records the generator settings and SHA-256 checksums for the three source CSVs. The repository includes a small CSV sample under `examples/` and the experiment results in `EXPERIMENT.md`. The scripts rebuild local caches, trained models and reports.

References: [PyTorch GRU](https://docs.pytorch.org/docs/stable/generated/torch.nn.GRU.html), [DataLoader](https://docs.pytorch.org/docs/stable/data.html), [BCEWithLogitsLoss](https://docs.pytorch.org/docs/stable/generated/torch.nn.BCEWithLogitsLoss.html), [NVIDIA monitoring](https://docs.nvidia.com/deploy/nvidia-smi/).
