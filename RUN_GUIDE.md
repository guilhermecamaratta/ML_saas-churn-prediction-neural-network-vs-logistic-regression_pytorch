# Run the churn studies

Open the repository folder in VS Code. From its PowerShell terminal, run:

```powershell
.\setup_environment.ps1
.\.venv\Scripts\python.exe run.py
```

Select `.venv\Scripts\python.exe` as the interpreter. The VS Code settings also point Run and Code Runner to that environment. The real-data analysis is now the default. It trains logistic regression and a dense neural network on UCI telecom customers and writes the README, metrics and examples/uci_dashboard.html. Use python run.py --study synthetic for the original 120,000-account simulation described in the sections below. The synthetic workflow reuses matching CSVs and the tensor cache, retrains the models and updates the scores and report. To keep an earlier experiment, preserve its results and checkpoints before retraining.

## Follow one run

1. **Generate data.** `1_generate_data.py` uses PyTorch to simulate daily behavior across accounts with different plans, sizes and weekly rhythms. Python handles dates and file I/O.
2. **Prepare data.** `2_prepare_data.py` reads and verifies the CSVs. Each input window contains the 90 days ending on a reference date. Each label describes cancellation over the following 30 days. Time gaps keep label horizons within their assigned split.
3. **Train both models.** `3_train_models.py` trains Logistic Regression on 58 indicators. The Artificial Neural Network (GRU) also reads the ordered daily history. Validation scores select the best epoch and final model.
4. **Score active accounts.** `4_predict_churn.py` writes calibrated probabilities for accounts still active on the simulation's final date. Their next 30 days are unobserved.
5. **Inspect the visuals.** `6_animate_network.py` renders a real forward pass. `export_portfolio.py` exports the public examples, model comparison and reports.

To benchmark the CPU and GPU separately, run `.\.venv\Scripts\python.exe 5_benchmark_gpu.py`. It times the same architecture and batch on both devices. CSV generation and parsing are outside that measurement.

## Read the output

Open `results/dashboard.html` in a browser. Filter the highest-risk 300 accounts by ID or minimum score. The local `results/current_predictions.csv` contains the full list. See the [walkthrough](PROJECT_WALKTHROUGH.md) for a guided example and [results](RESULTS_EXPLAINED.md) for the recorded run.

- **Average precision** evaluates ranking. A constant risk for all accounts gives AP equal to the fraction of positive labels.
- **Brier score** measures squared probability error. Lower is better.
- **Recall** measures the fraction of actual cancellations that received an alert. Compare models at the same number of alerts, because each one has its own threshold.
- **Precision at 100** measures how many of the top 100 accounts per date canceled. **Lift** divides this fraction by the churn rate for that date.

The last usage date is one signal alongside sessions, adoption, active users, integrations, tickets, billing and subscription details. The CSVs preserve raw activity. The models use transformed features based only on information available at prediction time. See the [data dictionary](DATA_DICTIONARY.md) for the never-used case.

## GPU settings on the tested laptop

The project environment uses PyTorch with CUDA 13.2 and a compatible NVIDIA driver. The packaged CUDA runtime supports the experiment. On the tested Windows / Python 3.15 combination, the cuDNN GRU path crashed during shutdown. The native `nn.GRU` path completed training on CUDA and exited normally.

Choose the NVIDIA compute graph in Task Manager or inspect `results/gpu_gru.csv` for driver samples of utilization, memory, power and temperature. To reduce graphics memory use, try a smaller batch. Add `--data-on-cpu` to keep history in system memory.

```powershell
.\.venv\Scripts\python.exe 3_train_models.py --batch 1024
```

The public repository includes code, small CSV samples, tests, the animation and measured reports. Large datasets, trained checkpoints and the virtual environment are generated locally.
