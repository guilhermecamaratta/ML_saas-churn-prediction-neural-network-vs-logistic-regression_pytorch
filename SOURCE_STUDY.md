# Which customer signals improve churn prediction?

The operating question is how many cancellations a team can identify when it can contact 1,000 accounts on each scoring date. The target is cancellation within the following 30 days. Scores are sorted within each date, with account ID breaking ties. Each account can appear on multiple dates and cancel only once. Precision measures cancellations per alert, and recall measures the share of all cancellations found. The precision–recall curves show other contact budgets.

## Measured results

On the original two test dates, the published GRU captured 207 of 6,520 cancellations with 2,000 alerts (10.35% precision, 3.17% recall). Logistic regression captured 188 (9.40%, 2.88%). Even perfectly targeted contacts could cover at most 30.67% of these cancellations with this queue.

On the original validation date, 878 of the 1,999 cancellations missed at the published GRU threshold still had frequent recent use (43.92%). Among unflagged renewals, 58.43% had frequent use after matching the missed accounts' plan and segment mix. Weekly cadence looked similar among false alerts (57.01%) and correctly flagged cancellations (57.60% after matching). This motivated measuring what users accomplish during visits.

In the separate scenario below, 79,263 account-date observations included 2,466 cancellations across five unused test dates. Each cell shows cancellations found at the same 5,000-alert budget. Each individual-source variant adds just that group to the same baseline.

| Inputs | Logistic regression | GRU |
| --- | ---: | ---: |
| Baseline | 356 | 340 |
| + Workflow completion | 409 | 411 |
| + Team adoption | 395 | 390 |
| + Billing history | 359 | 340 |
| + Support history | 363 | 349 |
| All sources | 424 | 434 |

The validation rule selected logistic regression with all sources (249 cancellations in 3,000 validation alerts). On test, it raised precision from 7.12% to 8.48% and recall from 14.44% to 17.19% over baseline logistic regression. That is 68 extra cancellations and 68 fewer false alerts. The paired recall gain was 2.76 percentage points (approximate 95% interval 1.38–4.14). The enriched GRU had the highest observed test count, with 434 detections and 8.68% precision. No candidate reached 75% precision and 75% recall together anywhere on its test curve. These two scenarios have different cohorts, churn mechanisms, queue shares and evaluation dates; their absolute scores answer different questions.

## Original cohort

The 120,000-account experiment uses its existing chronological split and saved logistic regression and GRU. Logistic regression uses 58 summary columns. The GRU also reads 90 days of observations. The original test dates have been used in previous project work. Treat the results as historical comparisons.

The GRU error audit uses only the August validation date. It compares false alerts with true alerts, and missed cancellations with accounts that renewed without an alert. For each comparison it also reweights the second group to match the first group's distribution across plan and business segment. Four overlapping indicators describe the accounts:

- A weekly-use proxy requires activity in at least four of the first eight weeks of the window and at most 16 active days across those eight weeks.
- Frequent recent use means activity on at least 12 of the last 30 days.
- Billing friction means any payment failure in the 90-day window.
- Recent support activity means at least one ticket opened in the last 30 days.

## Separate operational scenario

[The simulator](source_study_simulator.py) starts with 32,000 synthetic B2B accounts. Sponsor turnover, financial distress and weak product fit can start or resolve over time. They affect observable events and the probability of a future cancellation. Renewal also depends on account-level affinity and fresh random variation. These mechanisms and their coefficients are assumptions. The hidden conditions, account ID, time of cancellation and future activity are excluded from model inputs.

The simulator records four trailing-week snapshots per 30-day period. At each cutoff it selects still-subscribed accounts, exports their last 12 snapshots and later assigns a label from the next period's renewal draw. The first 13 eligible periods train the models. Three later periods select models, with the latest five eligible periods reserved for evaluation. Two unused cutoffs separate these stages. All variants within a split use identical accounts, labels, dates and budgets. Churn prevalence is left as generated.

| Variant | Observable inputs added to the scenario baseline |
| --- | --- |
| Baseline | Sessions, generic actions, ticket count, failed-payment indicator and seats |
| Workflow | Completed workflows, completions per session and elapsed days in consecutive snapshots without a completion. Elapsed days have snapshot-level resolution. |
| Adoption | Distinct weekly users per purchased seat and active administrator count |
| Billing | Days past due as observed at each snapshot, collection attempts and recovery after an unsuccessful attempt |
| Support | Age of an unresolved critical ticket, reopening and repeated incidents in the observed 12-snapshot history |
| All | Baseline plus all four groups |

Logistic regression and a 32-unit GRU receive the same 12 observations and recent-vs-average contrasts. The regression uses ordered columns. The GRU processes the sequence in PyTorch. Both use training data to fit their transforms. The validation contact budget determines the GRU epoch and the final model choice.

Paired intervals in the scenario summarize the change in recall among the accounts that actually cancelled, conditional on the observed queues. They capture sampling uncertainty on these dates. They do not capture uncertainty about the simulated business assumptions, training seeds or transfer to an actual SaaS company.

## Reproduce and inspect

Run the original project preparation and training first. Execute the following from the project root in the PyTorch environment. The optional argument points to a Python installation with NumPy, scikit-learn, and joblib. It defaults to the current interpreter.

```powershell
.\.venv\Scripts\python.exe experiment_source_study.py --tabular-python ..\saas-churn-tree-models\.venv\Scripts\python.exe
```

- [Experiment and evaluation](experiment_source_study.py) and [tabular training](source_study_linear.py). Use `--phase original` or `--phase scenario` to run one part.
- `results/source_study/original/metrics.json` contains the error audit and original two-model comparison.
- `results/source_study/scenario/metrics.json` contains the validation selection, all 12 test results, date-specific counts and the paired source comparisons. Each variant directory holds the fitted weights.
- `results/source_study/scenario/account_snapshots.csv.gz` contains one row per eligible account and cutoff, its latest source measurements, split and next-period label. `observations.npz` includes the full 12-snapshot input for each row. Its period index starts at zero; each simulated period has 30 days starting January 1, 2025.
- Each study directory includes `precision_recall.png` for inspection and `precision_recall.npz` with the full coordinates for every model. Curves are descriptive; the 1,000-contact policy was fixed before training.
