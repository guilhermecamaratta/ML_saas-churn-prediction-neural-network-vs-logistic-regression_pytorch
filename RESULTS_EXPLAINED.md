# Understanding the results

The dataset contains 120,000 synthetic business accounts and 35,436,944 daily records. Each example uses 90 days of history at a reference date to predict cancellation over the following 30 days.

| Period | Account-date examples | Observed churn |
|---|---:|---:|
| Train | 413,227 | 4.17% |
| Validation | 88,731 | 4.23% |
| Test | 159,612 | 4.08% |

## Reading the scores

**Artificial Neural Network (GRU)** had the highest validation average precision (AP). On the later test period its AP was 0.0799. A constant-risk score would have AP equal to the churn rate, 4.08%. AP measures ranking quality.

A 10% risk is about 2.4 times this test period's average risk.

At the validation-selected threshold of 0.090, the model flagged 44.75% of actual cancellations (recall). Among the alerts, 8.72% were followed by cancellation (precision).

Accuracy was 78.60%. Always predicting renewal would achieve 95.92% because churn is rare.

The Brier score fell from 0.23685 to 0.03861 after calibration. Lower values mean lower mean squared probability error.

## If the team could review 100 accounts per date

| Reference date | Cancellations in the top 100 | Precision | Lift |
|---|---:|---:|---:|
| 2025-10-27 | 10 | 10.0% | 2.44× |
| 2025-11-26 | 15 | 15.0% | 3.69× |

Lift compares the cancellation rate among the flagged accounts with the rate for that date. Estimating the effect of a retention offer would require a controlled intervention.

## What did the extra complexity buy?

The Artificial Neural Network (GRU) changed test AP by +0.00178 relative to Logistic Regression and took 85.0 times as long to train and evaluate. These are measurements from one simulated experiment. No confidence interval was estimated.

The neural network has **177,281 trainable parameters**. The default configuration has two recurrent layers of 128 units, a 128-neuron dense layer and a single output. See [the walkthrough](PROJECT_WALKTHROUGH.md) for the arithmetic.
The GPU reached 100.0% utilization and averaged 95.1% across driver samples during the neural run.
