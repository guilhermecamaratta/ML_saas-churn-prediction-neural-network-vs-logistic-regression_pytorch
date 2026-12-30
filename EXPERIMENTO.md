# Measured experiment

All observations below come from the local execution, not target scores.

Models: **Regressão Logística (Logistic Regression)** and **Rede Neural Artificial (GRU)**. GRU stands for Gated Recurrent Unit, a recurrent artificial neural network architecture.

- Distinct synthetic accounts: **120,000**.
- Observed account-days in CSV: **35,436,944**.
- Selected using validation AP: **Rede Neural Artificial (GRU)**.
- GPU: NVIDIA RTX 2000 Ada Generation Laptop GPU.
- PyTorch: 2.16.0+cu132; CUDA: 13.2.
- cuDNN enabled: False.

| Model | Validation AP | Test AP | Test ROC AUC | Test Brier | Total seconds |
|---|---:|---:|---:|---:|---:|
| Regressão Logística | 0.0815 | 0.0781 | 0.6973 | 0.0387 | 2.5 |
| Rede Neural Artificial (GRU) | 0.0847 | 0.0799 | 0.7019 | 0.0386 | 214.4 |

Rede Neural Artificial (GRU) — GPU telemetry: peak 100.0%; sampled mean 95.1%.

The peak is not a claim of sustained utilization or theoretical peak performance. Metrics reflect the simulator and do not establish real-world SaaS performance or retention uplift.

## Same-batch CPU/GPU benchmark

Measured GPU speedup: 40.8×.
Excludes CSV parsing, simulation and evaluation; includes forward/backward and optimizer steps.
