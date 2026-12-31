> This document describes the original synthetic SaaS/GRU study. The current real-data MLP and logistic regression analysis is explained in [README.md](README.md).

# Measured experiment

All observations below come from the local execution, not target scores.

Models: **Logistic Regression** and **Artificial Neural Network (GRU)**. GRU stands for Gated Recurrent Unit, a recurrent artificial neural network architecture.

- Distinct synthetic accounts: **120,000**.
- Observed account-days in CSV: **35,436,944**.
- Selected using validation AP: **Artificial Neural Network (GRU)**.
- GPU: NVIDIA RTX 2000 Ada Generation Laptop GPU.
- PyTorch: 2.16.0+cu132; CUDA: 13.2.
- cuDNN enabled: False.

| Model | Validation AP | Test AP | Test ROC AUC | Test Brier | Total seconds |
|---|---:|---:|---:|---:|---:|
| Logistic Regression | 0.0815 | 0.0781 | 0.6973 | 0.0384 | 2.1 |
| Artificial Neural Network (GRU) | 0.0851 | 0.0806 | 0.7030 | 0.0384 | 530.4 |

## Is the difference larger than the noise?

- GRU minus Logistic Regression, test AP: **+0.0025 (95% CI +0.0007 to +0.0042)**.
- GRU minus Logistic Regression solved to convergence: **+0.0010 (95% CI -0.0006 to +0.0026)**.

Intervals resample whole accounts. They exclude variation between training seeds and calendar periods.

## Runtime

Artificial Neural Network (GRU) — GPU telemetry: peak 100.0%; sampled mean 97.1%.

The peak is not a claim of sustained utilization or theoretical peak performance. Metrics reflect the simulator and do not establish real-world SaaS performance or retention uplift.

## Same-batch CPU/GPU benchmark

Measured GPU speedup: 40.8×.
Excludes CSV parsing, simulation and evaluation; includes forward/backward and optimizer steps.
