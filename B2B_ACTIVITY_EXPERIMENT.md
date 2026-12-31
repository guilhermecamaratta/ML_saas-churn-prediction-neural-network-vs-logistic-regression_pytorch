# Product usage and churn in a B2B SaaS

This local experiment asks two separate questions. Does a recurrent model add enough value to justify its cost over logistic regression? Does learning to forecast next week's product usage improve the recurrent model's churn ranking?

## Data and cutoffs

The input is the project's existing synthetic dataset. The new table contains transformations of recorded product activity, subscription attributes and support counts. No external customer records or new simulated events enter the experiment. Each row contains only information available by the end of its reference date.

| Indicator | Definition and source |
| --- | --- |
| Relative inactivity | Days since last use multiplied by the share of active days in the preceding 76-day baseline, excluding the latest 14 days. Also supplied as a log transform and a capped value. |
| Seat adoption | Mean daily active users divided by purchased seats, averaged over days with product use in the last 7, 30 or 90 days. The model also gets its square. This measures daily utilization and does not identify distinct monthly users. |
| Workflow intensity | Core actions per session and product features used per active day over 7, 30 and 90 days. Quiet windows yield zero. |
| Estimated support backlog | Reconstruct the running balance of tickets opened minus tickets resolved, starting at zero on the first window day and flooring at zero. Use the closing balance and its 7- and 30-day means. Tickets already open at the beginning can be missing. |
| Active weeks | Count the seven-day blocks with at least one active user in the last 84 days. |
| Core activity | Count days with at least one core action in the last 30 days. Compare with the previous 30-day period. |
| Seat adoption change | Difference in mean daily active users between the two latest 30-day periods, divided by seats. This version includes quiet days. |
| Integration change | Number of active integrations on the reference date minus the count 30 days earlier. |
| Billing friction | Count days with a recorded payment failure over 90 days. |

The exact names and order of all 24 columns are in `SIGNALS` in [experiment_b2b_activity.py](experiment_b2b_activity.py). These supplement the original 58 summary inputs. The earlier 18 engineered columns are shared with [experiment_precision_recall.py](experiment_precision_recall.py).

## Training design

- All three candidates use the same account-date rows, 30-day churn labels and train-only scaling. The linear model uses the 82 summary inputs. Both GRUs also read the daily signals in chronological order.
- The recurrent control and the multitask model each have one layer with 32 memory units, identical initial weights, batch ordering and training settings. The multitask loss adds 0.5 times the binary cross-entropy for the fraction of active days in the next seven days. The activity head reads only the shared recurrent memory. Future activity is collected only for the **training target**. Predictions for active subscriptions need only past data.
- The validation date determines the best recurrent epoch by average precision, the probability calibration and each candidate's F1 alert threshold. A separate fixed-workload comparison takes the highest-risk 5% of test observations across the two dates, matching the earlier experiment. The JSON also evaluates a separate 5% queue on each date.
- Fit time includes validation passes and early stopping for the GRUs. Scoring time covers the whole test set in batches, including model inference and calibration. Shared table preparation, file export and final metric computation are excluded. These timings are specific to this run and machine.
- Historical test dates have been examined in previous experiments. Their results are exploratory. Before acting on a model change, use a newer, non-overlapping period with fully observed 30-day outcomes and measure whether the additional customers reached justify the cost of intervention.

## Results on the existing test period

All models saw 159,612 account-date observations and 6,520 cancellations. Selecting the top 5% across both dates produces a queue of 7,981 alerts.

| Model | Found in queue | Precision in queue | Recall in queue | Test AP | Fit time | Time to score all test rows |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Logistic Regression | 794 | 9.95% | 12.18% | 0.08095 | 4.7 s | 0.011 s |
| Compact GRU | 771 | 9.66% | 11.83% | 0.08076 | 39.6 s | 0.684 s |
| Compact GRU with next-week activity target | 775 | 9.71% | 11.89% | 0.08087 | 42.1 s | 0.941 s |

The auxiliary target added four captured cancellations over the matched GRU control. The linear model captured 19 more than the multitask GRU and trained about nine times faster. With a fresh 5% queue on each date, the multitask model found 393 vs. 385 for logistic regression on October 27, and 373 vs. 404 on November 26. The order can change by date.

At the validation-selected F1 thresholds, the linear model had 8.72% precision and 39.43% recall. The multitask GRU had 8.77% precision and 41.55% recall. These thresholds produce different queue sizes. The original linear model in the published experiment had 8.71% precision and 34.82% recall at its own threshold.

## Follow-up experiment on recall

[experiment_recall.py](experiment_recall.py) fits logistic regression and a compact single-task GRU with 25 additional features. The features describe minutes and core actions per session, active seat adoption, integration use within each plan and changes in usage intensity. Recent days carry more weight, with half-lives of 7 and 30 days inside the original 90-day window. The GRU also receives the original daily sequence. Its training epoch is selected by validation recall at the contact budget.

The primary comparison allows each model to flag the highest-risk 20% of accounts **on each reference date**, rounding up and breaking tied scores by account ID. The 20% is an experimental contact budget. On the two existing test dates this produced exactly 31,924 alerts per model for 6,520 observed cancellations. The original README uses each model's own threshold and therefore reports different numbers.

| Model | Recall on Aug 28 validation | Recall on Sep 27 additional check | Oct–Nov cancellations found | Oct–Nov recall | Oct–Nov precision |
| --- | ---: | ---: | ---: | ---: | ---: |
| Published logistic regression | 41.85% | 41.67% | 2,690 | 41.26% | 8.43% |
| Previous B2B logistic regression | 43.66% | 42.59% | 2,752 | 42.21% | 8.62% |
| New logistic regression | 42.99% | 42.25% | 2,792 | 42.82% | 8.75% |
| Published GRU | 44.06% | 43.73% | 2,806 | 43.04% | 8.79% |
| New compact GRU | 43.87% | 42.56% | 2,796 | 42.88% | 8.76% |

Validation retained the previous B2B logistic regression and the published GRU within their families. The new linear model caught 40 more cancellations than the previous B2B model in October–November and 12 fewer in September. The new GRU caught 10 fewer than the published GRU in October–November and 41 fewer in September. The additional snapshot uses the original accounts still active on September 27, after validation outcomes matured. Its 30-day outcome window ends on October 27, before the first published test outcome window starts. It checks another month in the same synthetic population. The published test dates have already informed earlier experiments.

With a fixed score cutoff chosen to reach 75% recall on validation, the previous B2B linear model reached 73.44% recall and 6.94% precision in the published test period, with 68,948 alerts. The published GRU reached 72.64% recall and 7.02% precision, with 67,499 alerts. None of the seven candidates had a validation cutoff with precision and recall both at least 75%.

Run `python experiment_recall.py` after the B2B activity experiment. The new weights are in `results/recall_experiment/logistic.pt` and `gru.pt` in the same directory. Its `metrics.json` includes all seven models, results for a smaller 5% queue, validation-selected cutoffs, the September check and paired recall differences.

## Increasing the recurrent network's capacity

Run `python experiment_gru_capacity.py` on CUDA after preparing the data and training the published GRU. This experiment retains the original 90 daily steps and 58 summary inputs. A two-layer GRU with 128 hidden units per layer and a three-layer GRU with 192 units per layer both start from newly initialized weights with seed 42. Both use the same ordered minibatches of 2,048, AdamW, weighted binary cross-entropy, mixed-precision backpropagation and gradient clipping.

Each epoch visits all 413,227 training windows once. Training can continue for up to 18 epochs, with early stopping after four epochs without an improvement in the number of cancellations caught in the highest-risk 20% of validation accounts. Among tied epochs the earlier weights are retained. A separate comparison scores the original published checkpoint. See `results/gru_capacity/metrics.json` for training loss, validation recall by epoch, the selected models and the historical test comparison.

The published GRU retained the highest validation recall (44.06%). On the historical test dates the published network caught 2,806 cancellations, the retrained 2×128 control caught 2,785 and the 3×192 network caught 2,817, each with 31,924 alerts. Expanding from 177,281 to 595,009 parameters added 11 detections over the published checkpoint. The approximate paired 95% interval for that recall difference spans −0.36 to +0.70 percentage points. This was a single-seed comparison. The larger model trained for 14 epochs and reached its best validation recall at epoch 10.

## Extending the observation window

Run `python experiment_annual_history.py` to reproduce the comparison. It continues the original 120,000-account synthetic cohort for 730 days in memory. Before fitting, it verifies every original account profile, first-year cancellation date and all 35,436,944 observed daily records against the original cached data. The inputs contain observable usage, subscription attributes and support counts. The prediction target remains cancellation over the next 30 days.

Both lookbacks use the same six training snapshots, one validation snapshot and three subsequent test snapshots. Both models receive recent daily and weekly summaries. Logistic regression and a 32-unit GRU also receive up to 12 chronological blocks of 30 or 31 days. The 90-day control masks the oldest nine blocks. This comparison tests additional monthly context in a closed cohort of surviving accounts. Daily patterns within the older blocks and customers with less than a year of history require separate evaluation.

| Model | History | Cancellations found | Recall | Precision |
| --- | ---: | ---: | ---: | ---: |
| Logistic regression | 90 days | 2,322 | 44.71% | 7.58% |
| Logistic regression | 365 days | 2,310 | 44.47% | 7.54% |
| Compact GRU | 90 days | 2,314 | 44.55% | 7.56% |
| Compact GRU | 365 days | 2,330 | 44.86% | 7.61% |

Each model issued 30,623 alerts across the three test dates, with 5,194 observed cancellations. The annual GRU caught 16 more cancellations overall and fewer on the first test date. Its paired recall change was +0.31 percentage points (approximate 95% interval from −0.33 to +0.95 points). The linear model changed by −0.23 points (−0.95 to +0.49). See `results/annual_history/metrics.json` for dates, epoch selection and per-date results.

## Run and inspect

Run `python experiment_b2b_activity.py` in the project environment after preparing the dataset. Outputs live in `results/b2b_activity/`.

| File | Contents |
| --- | --- |
| `account_signals.csv.gz` | One row per historical or latest active account-date, with the 24 observable indicators. |
| `metrics.json` | Threshold metrics, fixed alert volumes, date-specific results, training epochs, timings and paired account-bootstrap intervals for test AP. |
| `current_logistic.csv`, `current_gru.csv`, `current_gru_multitask.csv` | The latest active subscriptions scored separately by each candidate. |
| `logistic.pt`, `gru.pt`, `gru_multitask.pt` | Fitted weights, ordered feature names, added-feature scaling, calibration, alert threshold and dataset signature. The original input normalization is stored in the matching dataset cache. |

## Measurements worth collecting in a real SaaS

| Business question | Raw fields to collect | Example pre-cutoff feature |
| --- | --- | --- |
| Did adoption narrow to one person? | Account ID, pseudonymous member ID, event time, core event name, effective-dated seat entitlement | Distinct core users in 28 days divided by licensed seats, and share of core events from the busiest member |
| Is the customer's main workflow still working? | Account ID, workflow ID, attempt time, completion time, outcome | Successful runs divided by attempts, change from the previous four weeks, days since the last successful run |
| Is a critical issue going unresolved? | Account ID, ticket ID, priority and timestamped status history | Age of the oldest unresolved high-priority ticket at the reference date |
| How close is the next renewal? | Account ID, contract version, version timestamp, next scheduled renewal | Days to the next renewal according to the contract version known at prediction time |

Join sources by account and time. Keep both event time and the time the source became available, preserve historical contract and licensing changes, and distinguish absent telemetry from a measured zero. Backtest these additions on observed cancellations once real records with sufficient follow-up are available.
