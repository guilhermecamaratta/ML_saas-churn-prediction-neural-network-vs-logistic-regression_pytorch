> This document describes the original synthetic SaaS/GRU study. The current real-data MLP and logistic regression analysis is explained in [README.md](README.md).

# CSV data dictionary

The files use UTF-8, comma-separated fields, a header row, ISO dates (YYYY-MM-DD) and a decimal point. Currency is Brazilian reais (BRL) throughout the simulation. An ID such as C000001 identifies a business account, which can have multiple users.

## customers.csv

| Column | Type | Meaning |
|---|---|---|
| customer_id | Text | Unique join key, excluded from model inputs |
| plan | Category | essential, professional or enterprise |
| segment | Category | agency, consulting, technology or services |
| seats | Integer | Purchased licenses, fixed throughout the simulation |
| monthly_fee | Decimal | Monthly subscription price in BRL |
| signup_date | Date | Start of the customer relationship, before the observed history begins |

## daily_usage.csv

One row per account per day, including idle days, through cancellation or the end of the simulation. At prediction time the observation window ends on the reference date.

| Column | Type | Meaning |
|---|---|---|
| customer_id | Text | Account identifier |
| date | Date | Observation day |
| active_users | Integer | Users who used the platform that day |
| sessions | Integer | Sessions across all users |
| core_actions | Integer | Actions that deliver the product's main value |
| usage_minutes | Integer | Total minutes spent in the product |
| features_used | Integer | Number of product features used that day |
| active_integrations | Integer | Integrations available to the account |
| tickets_opened | Integer | New support tickets |
| tickets_resolved | Integer | Resolved support tickets, including older ones |
| payment_failures | 0 or 1 | Failed renewal attempt that day |
| days_since_last_use | Integer | Days since the latest observed activity, zero on an active day |
| never_used | 0 or 1 | One when no activity has been observed since the simulation began. In this case the daily counter uses days since signup as a proxy. |

## subscriptions.csv

| Column | Type | Meaning |
|---|---|---|
| customer_id | Text | Account identifier |
| date | Date | Effective event date |
| event | Category | start or ended_without_renewal |

Subscription events establish the target retrospectively. The simulation has monthly renewals, one attempt per cycle and no reactivation after churn. The future cancellation date is excluded from features.

## samples.csv

The prediction unit is an account at a reference date. The same account can appear at multiple dates.

| Column | Meaning |
|---|---|
| customer_id | Account active on the reference date |
| reference_date | Last day visible to the model |
| label_end_date | Reference date plus 30 days, inclusive |
| split | train, validation or test |
| churn_30d | One if cancellation occurs after the reference date and on or before the label end date |
| days_since_last_use | Recency counter at the reference date |
| never_used | Indicates an account without observed usage |

## The 58 summary indicators

Both models receive 11 last-day values, 27 means (nine counts over 7, 30 and 90 days), nine weekly changes, one active-day fraction over 30 days, three plan indicators, four segment indicators, seats, monthly fee and customer tenure. Each weekly change compares the latest seven days with the previous seven. The Artificial Neural Network (GRU) also reads the 11 daily variables in order.

Daily values, seats, price and tenure use `log1p`. The active-day fraction and one-hot categories retain their original scale before standardization. Means and trends are computed from log-transformed daily values. Training-period statistics determine the final standardization. The checkpoint stores the names and order of the summary indicators. Plans and segments stay fixed. Upgrades, NPS surveys, support messages and ticket handling times are outside this simulation.

## current_predictions.csv

| Fields | Meaning |
|---|---|
| customer_id, reference_date | Account and scoring date |
| last_usage_date, days_since_last_use, never_used | Last observed activity and recency. Date and recency are blank for accounts with no observed activity. |
| active_days_30d, monthly_fee | Recent frequency and subscription value |
| logistic_regression_risk, neural_network_gru_risk | Calibrated 30-day risk from each model |
| selected_model_id, selected_model | Internal identifier and display name of the validation-selected model |
| churn_risk_30d, above_validation_threshold | Selected model's calibrated risk and binary alert |
| observed_signals | Descriptive history such as a week-over-week drop in core actions |

The complete local export includes every active account. The public [sample](examples/current_predictions.csv) contains the 300 highest risk scores. Observed signals describe activity. Estimating which behaviors caused a cancellation requires a different study.
