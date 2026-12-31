# Customer Churn Prediction — Neural Network vs. Logistic Regression

Predict cancellation using real customer data and compare two interpretable evaluation paths in PyTorch.

![A trained MLP turns nine customer measurements into a churn alert. Two grids show all 96 hidden neurons and a sigmoid curve maps the final score to a probability.](assets/uci-network.gif)

Follow one test customer through the trained MLP. Moving pulses illustrate the flow between sampled neurons. The two grids show all 64 and 32 hidden units, with brighter cells for stronger activations. The pink curve shows how the score becomes a probability. [Still image](assets/uci-network.png) · [Animation code](animate_uci_network.py) · [Prediction evidence](assets/uci-network.json)

**Illustrated project guide (PDF, 10 pages)** · [English](docs/guides/churn-guide-en.pdf) · [Português](docs/guides/churn-guide-pt-br.pdf)

The neural network reached **83.84% precision and 75.45% recall** on 622 test customers. Its 99 alerts captured 83 of 110 cancellations and included 16 renewing customers. Logistic regression captured 66 cancellations with 36 false alerts.

This analysis uses **Iranian Churn**, with 3,150 real telecom customer records. The nine input indicators summarize the first nine months. The label records cancellation status at month 12, leaving a three-month planning gap. These measurements evaluate telecom customer classification. Application to SaaS B2B requires validation with SaaS customer outcomes. Source and attribution appear below.

[Open the interactive report](https://guilhermecamaratta.github.io/ML_saas-churn-prediction-neural-network-vs-logistic-regression_pytorch/examples/uci_dashboard.html) · [Complete metrics](examples/uci_metrics.json) · [Original synthetic GRU study](SYNTHETIC_STUDY.md)

## Earlier experiment — a GRU learning from synthetic SaaS activity

![Earlier synthetic experiment: the GRU reads 90 daily observations, carries memory through recurrent layers and estimates churn risk](assets/gru-network-unrolled.gif)

The project began with **120,000 simulated B2B SaaS accounts**. The GRU read each account's previous 90 days of activity in order and combined its learned memory with 58 account indicators to estimate cancellation over the next 30 days. This animation explains the daily sequence, recurrent memory, reset and update gates, and the final risk calculation.

That experiment helped us study neural networks, but its cancellation process included hidden conditions and random renewal outcomes. At its original alert cutoff, the GRU achieved **8.78% precision and 43.54% recall**. Experiments with more layers, additional indicators and longer history produced limited gains. We then adopted a public dataset of **observed customer outcomes** to evaluate the approach on real records and investigate whether stronger predictive performance was possible.

The UCI data summarize nine months in a single row per customer. A **dense MLP with 64 and 32 hidden neurons** fits that input structure. Its later analysis reached **83.84% precision and 75.45% recall** on the reported customer split. The data source, observation window and prediction horizon changed along with the architecture. Comparing GRU and MLP performance directly would require the same inputs, customers and evaluation design. The current evidence concerns real telecom subscribers; applying it to SaaS requires SaaS validation.

[Explore the original GRU study and its results](SYNTHETIC_STUDY.md) · [Read the controlled improvement experiments](B2B_ACTIVITY_EXPERIMENT.md)

## Model comparison

The positive class is **a customer who cancels**. Each model raises an alert when the predicted risk reaches its cutoff. A lower cutoff can catch more cancellations but also trigger more false alerts.

**How did we choose the cutoff?** We tried different cutoffs on the validation customers. For each cutoff, we recorded the lower of precision and recall. We chose the cutoff with the highest such value so that both metrics would be as strong as possible together.

For the MLP, a cutoff of about **47.39%** gave **77.91% precision** and **77.91% recall** on 623 validation customers. We selected the training epoch by validation average precision. The table below shows results on **622 different test customers** with both models and their cutoffs held fixed.

| Test metric | Logistic regression | Neural network (MLP) | Plain-English meaning |
| --- | ---: | ---: | --- |
| Precision | 64.71% | 83.84% | Of the customers flagged for churn, how many actually cancelled? Higher is better. |
| Recall / sensitivity | 60.00% | 75.45% | Of all customers who cancelled, how many received an alert? Higher is better. |
| F1 score | 0.6226 | 0.7943 | Balances precision and recall using their harmonic mean. Higher is better. |
| Average precision (AP) | 0.7451 | 0.9199 | Summarizes the precision–recall curve across score cutoffs. Higher is better. |
| ROC AUC | 0.9165 | 0.9809 | How often a cancelling customer ranks above a renewing customer. Higher is better. |
| Log loss | 0.2551 | 0.1326 | Measures probability errors and penalizes confident mistakes strongly. Lower is better. |
| Brier score | 0.0807 | 0.0431 | Average squared error between predicted probability and the actual outcome. Lower is better. |
| Accuracy | 87.14% | 93.09% | Share of all customers classified correctly, including renewals. Read alongside recall. |
| Specificity | 92.97% | 96.88% | Share of renewing customers correctly left without an alert. Higher is better. |
| Balanced accuracy | 76.48% | 86.16% | Average of recall and specificity, giving both classes equal weight. |

AP is the recall-weighted average of precision values, computed with tied scores grouped. It is the reported PR-curve summary. A trapezoidal PR-AUC can have a different value. A model's ROC AUC and AP describe its ranking across cutoffs. Precision, recall, F1 and accuracy in the table describe its validation-selected alert cutoff.

**Why accuracy alone is insufficient.** Renewal accounts for 512 of 622 test customers. Predicting renewal for everyone would have **82.32% accuracy and 0% recall**. Test churn prevalence is 17.68%, providing a random-ranking AP reference of about 0.1768.

## Confusion matrices in everyday terms

| Test outcome | Logistic regression | Neural network (MLP) | What happened |
| --- | ---: | ---: | --- |
| True positives (TP) | 66 | 83 | An alert correctly identified a customer who cancelled. |
| False positives (FP) | 36 | 16 | An alert was issued for a customer who renewed. |
| False negatives (FN) | 44 | 27 | A customer cancelled without an alert. |
| True negatives (TN) | 476 | 496 | A renewing customer correctly received no alert. |

The MLP found **17 additional cancellations** and produced **20 fewer false alerts** at the two chosen cutoffs. It issued 99 alerts versus 102 for logistic regression. These are detections of subsequent cancellations. Quantifying cancellations prevented by outreach requires an intervention study.

## Prioritizing a fixed contact list

Both models rank the same 622 customers. The following results use exactly 100 contacts per model, independent of their alert cutoffs. Source-row order breaks equal-score ties.

| Ranking metric | Logistic regression | Neural network (MLP) | Plain-English meaning |
| --- | ---: | ---: | --- |
| Precision@100 | 65.00% | 84.00% | Cancellation share among the 100 highest-risk customers. |
| Recall@100 | 59.09% | 76.36% | Share of all 110 cancellations found in that same 100-contact queue. |
| AP@100 | 0.5889 | 0.8165 | Rewards placing cancellations early in the top 100. Denominator is min(100, all cancellations). |
| NDCG@100 | 0.7243 | 0.8790 | Rewards correct prioritization near the top, compared with an ideal ordering. |
| Reciprocal rank@100 | 1.0000 | 1.0000 | Inverse position of the first cancelling customer in this single list. |

AP@100 describes one list. MAP@100 would average AP@100 over multiple independently defined lists. MRR would average reciprocal rank over such lists. In revenue discussions, MRR also stands for monthly recurring revenue. The task here predicts a binary outcome. MAE, MSE, RMSE, MAPE and R² become appropriate when a separate model predicts a continuous quantity such as revenue lost or time until cancellation. A regression metric is defined by the outcome type. Logistic regression performs classification.

| Continuous-outcome metric | Example interpretation for a revenue-loss model | Applicability here |
| --- | --- | --- |
| MAE | Average absolute error in currency units, such as an average miss of $50 | Requires a revenue target |
| MSE / RMSE | Squared errors emphasize large mistakes. RMSE returns to the original currency unit | Requires a continuous target |
| MAPE | Average absolute percentage error. Zero or tiny actual values make it unstable | Requires a suitable nonzero continuous target |
| R² | Improvement in squared error over predicting the mean. Can be negative for a poor model | Requires a continuous target |

## Probability quality

![Precision–recall and probability reliability](assets/uci-performance.png)

Log loss and Brier score assess the predicted probabilities. The reliability diagram compares mean predicted risk with the observed cancellation share in five probability bins. Calibration means that, for example, about 20% of customers assigned a 20% risk actually cancel. Bins in this small test sample can be noisy. The pilot reports raw model probabilities. Fitting a probability calibrator would require validation design that also accounts for selecting epochs and cutoffs.

## What the code does

1. Download the UCI archive and verify its SHA-256 digest.
2. Load nine observed indicators. Exclude customer status, customer value and age variables.
3. Reuse the frozen split with 1,905 training, 623 validation and 622 test rows. Keep identical nine-feature profiles together. Fit standardization on training rows only.
4. Fit logistic regression with L-BFGS and a dense neural network with backpropagation and AdamW. Every minibatch computes logits, binary cross-entropy, gradients and a weight update.
5. Select the network epoch by validation AP, with a maximum of 150 epochs and patience of 20. Select each model's score cutoff using validation.
6. Evaluate the test customers and export metrics, predictions, trained weights, plots and this report.

The MLP has nine inputs, hidden layers of **64 and 32 neurons**, ReLU activations, dropout and one output logit. Sigmoid converts that logit into a cancellation probability. Its selected epoch is **105**. Logistic regression learns one coefficient per feature and an intercept. Both models run on the CPU for this small dataset. PyTorch supports the original GRU experiment on CUDA.

## Run the analysis

```powershell
.\setup_environment.ps1
.\.venv\Scripts\python.exe run.py
```

The default command trains both real-data models and rebuilds the report. Direct training and prediction commands also work independently.

```powershell
.\.venv\Scripts\python.exe experiment_uci_churn.py
.\.venv\Scripts\python.exe predict_uci_churn.py --input customer_indicators.csv --model mlp --output predictions.csv
.\.venv\Scripts\python.exe -m unittest discover -s tests -p "test_*.py"
```

The input CSV needs the nine column names listed in `FEATURES` in `experiment_uci_churn.py`. Each row must contain the same indicator definitions and observation horizon as training.

| File or folder | What to inspect |
| --- | --- |
| [experiment_uci_churn.py](experiment_uci_churn.py) | Dataset verification, input features, model architectures, training, validation, cutoffs and test evaluation |
| [predict_uci_churn.py](predict_uci_churn.py) | Where new customer probabilities and alerts are computed from saved weights |
| [evaluation.py](evaluation.py) | Precision, recall, F1, AP, ROC AUC, accuracy, Brier and log-loss calculations |
| [export_uci_report.py](export_uci_report.py) | How tables, graphs, animation and dashboard are generated from test outputs |
| [animate_uci_network.py](animate_uci_network.py) | Actual trained weights and activations used in the animated customer prediction |
| [examples/uci_churn_split.csv](examples/uci_churn_split.csv) | Frozen assignment of each original source row to train, validation or test |
| [examples/uci_customers.csv](examples/uci_customers.csv) | Original public customer table from UCI, distributed under CC BY 4.0 |
| [examples/uci_metrics.json](examples/uci_metrics.json) | Published numerical evidence for the tables |
| [examples/uci_dashboard.html](examples/uci_dashboard.html) | Interactive threshold and metric explorer |
| `results/uci_churn/logistic.pt`, `mlp.pt` | Locally generated model weights, preprocessing statistics and chosen cutoffs |
| `results/uci_churn/test_predictions_*.csv` | Every test probability, actual outcome and alert |
| [requirements.txt](requirements.txt) | PyTorch, NumPy, Matplotlib and Pillow. CSV and download operations use the Python standard library |
| [SYNTHETIC_STUDY.md](SYNTHETIC_STUDY.md) | Earlier simulated SaaS study with 90-day GRU sequences and its own metrics |

Use `python run.py --study synthetic` to reproduce the earlier synthetic experiment. Its numbered scripts, GIF and dashboard describe that simulation.

## How far the evidence goes

This is a **single-seed customer split**. The test partition was examined in earlier pilot comparisons. It supports an exploratory within-dataset result. The public file contains aggregated customer rows and lacks calendar dates for a future-month backtest. Grouping identical inputs reduces exact-copy overlap but cannot establish independence of similar records. Evaluating new cohorts and repeated group-aware splits would measure robustness.

The nine inputs are call failures, complaints, subscription length, charge amount, seconds of use, call frequency, SMS frequency, distinct called numbers and tariff plan. The choice excludes active/inactive status, the derived customer-value variable and age fields to keep the input interpretation clear. Predictive associations here do not establish causes of churn.

## Data attribution and references

Iranian Churn [Dataset] (2020), UCI Machine Learning Repository. DOI [10.24432/C5JW3Z](https://doi.org/10.24432/C5JW3Z). Licensed under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The analysis selects nine columns, groups identical profiles and applies training-only standardization. The script downloads the original archive from UCI. [Dataset documentation](https://archive.ics.uci.edu/dataset/563/iranian+churn+dataset)

[Metric definitions](https://scikit-learn.org/stable/modules/model_evaluation.html) · [PyTorch linear layers](https://docs.pytorch.org/docs/stable/generated/torch.nn.Linear.html) · [Binary cross-entropy with logits](https://docs.pytorch.org/docs/stable/generated/torch.nn.BCEWithLogitsLoss.html)
