> This document describes the original synthetic SaaS/GRU study. The current real-data MLP and logistic regression analysis is explained in [README.md](README.md).

# Understanding the results

The dataset contains 120,000 synthetic business accounts and 35,436,944 daily records. Each example uses 90 days of history at a reference date to predict cancellation over the following 30 days.

| Period | Account-date examples | Observed churn |
|---|---:|---:|
| Train | 413,227 | 4.17% |
| Validation | 88,731 | 4.23% |
| Test | 159,612 | 4.08% |

## Reading the scores

**Artificial Neural Network (GRU)** had the highest validation average precision (AP). On the later test period its AP was 0.0806. A constant-risk score would have AP equal to the churn rate, 4.08%. AP measures ranking quality.

A 10% risk is about 2.4 times this test period's average risk.

At the validation-selected threshold of 0.073, the model flagged 43.54% of actual cancellations (recall). Among the alerts, 8.78% were followed by cancellation (precision).

Accuracy was 79.22%. Always predicting renewal would achieve 95.92% because churn is rare.

After calibration the mean predicted risk was 4.12%, compared with 4.08% observed churn.

The Brier score fell from 0.22835 to 0.03836 after calibration. Most of that drop undoes the class weighting used in training. Giving every account the average risk would score 0.03918, so the model reduces squared probability error by 2.1% relative to that reference.

## If the team could review 100 accounts per date

| Reference date | Cancellations in the top 100 | Precision | Lift |
|---|---:|---:|---:|
| 2025-10-27 | 11 | 11.0% | 2.68× |
| 2025-11-26 | 17 | 17.0% | 4.18× |

Lift compares the cancellation rate among the flagged accounts with the rate for that date. With so few cancellations in each top 100, differences between dates can be chance. Estimating the effect of a retention offer would require a controlled intervention.

## Comparing models at the same number of alerts

Each model has its own threshold, so one can raise more alerts and gain recall that way. Fixing the number of alerts removes that effect.

| Alerts | GRU recall | Logistic Regression recall |
|---:|---:|---:|
| 1,596 (1%) | 2.62% | 2.38% |
| 7,981 (5%) | 11.81% | 11.61% |
| 15,961 (10%) | 22.76% | 22.02% |
| 31,922 (20%) | 43.07% | 41.20% |

## What did the extra complexity buy?

The Artificial Neural Network (GRU) changed test AP by +0.0025 (95% CI +0.0007 to +0.0042) relative to Logistic Regression and took 251 times as long to train and evaluate. The interval stays above zero, so the GRU's advantage exceeds account-sampling noise.

GRU epochs took from 12 to 52 seconds in this run. Laptop power limits change the GPU clock, so treat the time ratio as specific to this machine.

The baseline stops when validation AP stalls. As a check, the same regression solved to convergence without class weights reached a test AP of 0.0796. Against it, the GRU's difference is +0.0010 (95% CI -0.0006 to +0.0026). The interval includes zero, so this test does not separate the two models.

The intervals resample whole accounts because the same account appears on several dates. They cover one training seed, one validation date and two test dates from one simulated experiment.

The neural network has **177,281 trainable parameters**. The default configuration has two recurrent layers of 128 units, a 128-neuron dense layer and a single output. See [the walkthrough](PROJECT_WALKTHROUGH.md) for the arithmetic.
The GPU reached 100.0% utilization and averaged 97.1% across driver samples during the neural run.
