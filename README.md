# SaaS Churn Lab — PyTorch

Predict whether a paying B2B SaaS account will end its subscription without renewal within the next 30 days, using its previous 90 days of activity.

This project uses **120,000 distinct synthetic accounts**. The authoritative datasets are **UTF-8 CSV files**. Code and instructional comments are in Portuguese; all numerical modelling uses PyTorch.

## Watch the Artificial Neural Network process an account

![Rede Neural Artificial GRU: 90 daily steps, recurrent memory, 58 account indicators and churn risk](assets/rede-neural-gru.gif)

**Rede Neural Artificial (GRU)** means an artificial neural network using **Gated Recurrent Units**. Follow the five columns from daily usage to the calibrated 30-day cancellation risk. Each circle in the two GRU columns stands for one sampled memory unit. Its brightness shows the magnitude of its actual hidden state for the day on screen. The curved arrows carry memory into the next day. After day 90, the dense layer combines the final 128 memory values with 58 account indicators. The two GRU layers and the prediction head share a total of **177,281 trainable parameters**.

The animation follows a forward prediction for one synthetic account. The lines and pulses illustrate connections and signal flow. **Regressão Logística (Logistic Regression)** is the separate baseline used for comparison. [Static poster](assets/rede-neural-gru.png) · [Animation metadata](assets/rede-neural-gru.json). Regenerate with `python 6_animar_rede.py` from the project environment.

## Why two models?

- **Regressão Logística (Logistic Regression):** a reference classifier with 58 account-level indicators, implemented with `nn.Linear` and `BCEWithLogitsLoss`.
- **Rede Neural Artificial (GRU) / Artificial Neural Network:** the same indicators plus the ordered daily activity sequence, using `nn.GRU`. **GRU means Gated Recurrent Unit (Unidade Recorrente com Portas)**, a recurrent artificial neural network architecture.

They are separate candidates, not an ensemble. The highest validation average precision selects the model used for final local scoring. A more complex model is allowed to lose. The GRU also has a nonlinear prediction head, so a performance difference cannot be attributed solely to temporal memory.

## Rede Neural Artificial (GRU) compared with Regressão Logística

![Detection lines with actual cancellations on X and flagged cancellations on Y. The recurrent artificial neural network has slope 0.4475 and logistic regression has slope 0.3261.](assets/comparacao-modelos.png)

The slope is **recall**. At the alert thresholds chosen on validation data, the **Rede Neural Artificial (GRU)** flagged **2,918 of 6,520** cancellations in the test period. **Regressão Logística** flagged **2,126**. The dots show those measured counts. The lines show how many cancellations each model would flag at other volumes if its recall stayed the same. They describe aggregate detection, while the models themselves predict risk for individual accounts. [Test metrics](exemplos/metricas.json)

## Features

Plan, business segment, seats, monthly subscription value, tenure, active users, sessions, core actions, minutes of use, adopted features, integrations, opened and resolved support tickets, payment failures, **days since last activity**, and an explicit never-used flag. Daily features are transformed with `log1p`; account indicators include last observed values, 7/30/90-day means, weekly changes, and the fraction of active days in the last month.

The latest-use signal is one input among many. It does not define the target. Hidden simulator variables are excluded from the datasets and model inputs.

## Run on Windows + NVIDIA

Validated environment details and measured results are recorded under `resultados/` after execution. CUDA dependencies are isolated in `.venv`; the global Python environment is not changed.

Run these commands in PowerShell from the project folder:

```powershell
.\preparar_ambiente.ps1
.\.venv\Scripts\python.exe executar.py
.\.venv\Scripts\python.exe 5_benchmark_gpu.py
```

If PowerShell script execution is restricted, install without changing that policy:

```powershell
uv venv .venv
uv pip install --python .venv\Scripts\python.exe -r requirements.txt
.\.venv\Scripts\python.exe executar.py
```

The full experiment generates tens of millions of daily CSV records and can take several minutes or longer. Each numbered step can also run independently. A matching dataset is reused; a conflicting generator configuration is rejected instead of overwriting existing CSVs. Use a separate project copy for a smaller experiment, e.g. `executar.py --clientes 5000`.

1. `1_gerar_dados.py` — vectorized PyTorch simulation; export customer, activity and subscription CSVs.
2. `2_preparar_dados.py` — read and hash-check the CSVs; build historical windows and temporal splits.
3. `3_treinar_modelos.py` — train both candidates; fit probability calibration and select a threshold using validation data.
4. `4_prever_churn.py` — score active accounts at the dataset's final date; export predictions and a standalone HTML dashboard.
5. `5_benchmark_gpu.py` — compare CPU and GPU training throughput on the same resident batch of observed windows.

`--lote`, `--neuronios`, `--camadas` and epoch arguments expose the main training choices. `--dados-na-cpu` keeps history in system RAM. `--amp` is an explicit experimental switch; the default training uses float32, with supported TF32 paths enabled. No power limits or GPU settings are changed.

The measured full run uses batches of 4,096 on the 8 GB NVIDIA GPU. Reduce `--lote` on devices with less available memory. Batch-size tuning was based on hardware throughput, not test-set scores.

On the tested Windows / Python 3.15 environment, the cuDNN GRU path completed forward/backward but crashed during process shutdown. `modelos.py` therefore disables cuDNN on that specific platform/runtime combination. `nn.GRU` still runs on CUDA through PyTorch's native implementation; the recorded benchmark measures that actual path. Normal process exit was verified.

## Data and outputs

| File | Contents |
|---|---|
| `dados/clientes.csv` | One row per account; synthetic identifiers, plan, segment, seats, price and registration date |
| `dados/uso_diario.csv` | One row per observed account-day, through subscription termination |
| `dados/assinaturas.csv` | Subscription start and actual termination events; used to build labels |
| `dados/amostras.csv` | Reference date, label horizon, temporal split, label and recency |
| `dados/manifesto.json` | Exact account/row counts, sizes, generation seed and SHA-256 hashes |
| `resultados/previsoes_atuais.csv` | Risk scores for all accounts active on the final dataset date |
| `resultados/dashboard.html` | Local interactive summary and top 300 accounts |
| `resultados/metricas.json` | Validation/test metrics, confusion matrices, per-date top-100 precision and lift |
| `resultados/historico_treinamento.csv` | Epoch loss, validation AP, training duration and throughput |
| `resultados/gpu_*.csv` | Real driver samples during training |
| `modelos/*.pt` | Model state, calibration, threshold and training preprocessing metadata |
| `cache/tensores.pt` | Rebuildable local tensor cache; CSVs remain the source of truth |

See [DICIONARIO_DADOS.md](DICIONARIO_DADOS.md) for the schema, [LEIA-ME.pt-BR.md](LEIA-ME.pt-BR.md) for execution, and **[ENTENDA_O_PROJETO.md](ENTENDA_O_PROJETO.md)** for a beginner-friendly explanation of every modelling stage and how to interpret results.

## Evaluation design

Only accounts still active at each reference date are scored. Labels are positive exactly when termination occurs in `(reference_date, reference_date + 30 days]`. A complete future horizon is required. The daily CSV contains the full simulated year, but each feature window ends at its own reference date.

Training label windows finish before validation feature cutoff dates begin. Validation label windows similarly finish before the test cutoff dates begin. Preprocessing statistics use training-period observations only. Account identifiers and termination dates are never model inputs. Accounts may appear at multiple dates: this evaluates future risk for an existing customer base, not generalization to entirely unseen companies. Repeated observations are correlated; metrics do not imply independent observations or a confidence interval.

Reported PR metric is **average precision (AP)**, with ties grouped. We also report ROC AUC, Brier score, log loss, precision, recall, F1 and per-date top-100 prioritization. Weighted training loss addresses class imbalance; a positive affine logit calibration is fitted on validation data. Threshold selection maximizes validation F1, not a claimed business profit objective. Calibration is assessed on untouched future test observations.

The dashboard's descriptive usage flags are **not causal explanations or feature attributions**. Monthly revenue is context, not a claim of revenue saved. High risk does not establish that a retention intervention will work; measuring its causal effect requires a controlled experiment.

## Validation

```powershell
.\.venv\Scripts\python.exe -m unittest discover -s testes -p 'test_*.py' -v
.\.venv\Scripts\python.exe testes\auditar_base.py
```

Tests cover tied and perfect prediction metrics, temporal window boundaries, invariance to future activity, gradient flow, and monotonic calibration. The full-data audit verifies horizon labels, partition boundaries, account eligibility and recency consistency.

## Limitations and publication

**All accounts and behaviours are synthetic.** Results demonstrate learning in the documented simulation, not validated performance on a real SaaS. The generator includes seasonality, weekly usage, disengagement shocks, support/payment effects and stochastic cancellations. It is not an empirically fitted customer simulator.

Large CSVs, local caches, model binaries, the virtual environment and generated outputs are excluded from Git. Regenerate them from the scripts. A small public CSV sample and a measured experiment summary are provided under `exemplos/` and `EXPERIMENTO.md`. No real names, brands, customer data or credentials are needed. Publishing to GitHub is a separate step; this project does not publish automatically.

References: [PyTorch GRU](https://docs.pytorch.org/docs/stable/generated/torch.nn.GRU.html), [DataLoader](https://docs.pytorch.org/docs/stable/data.html), [BCEWithLogitsLoss](https://docs.pytorch.org/docs/stable/generated/torch.nn.BCEWithLogitsLoss.html), [NVIDIA monitoring](https://docs.nvidia.com/deploy/nvidia-smi/).
