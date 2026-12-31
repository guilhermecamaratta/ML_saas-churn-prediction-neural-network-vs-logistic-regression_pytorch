> This document describes the original synthetic SaaS/GRU study. The current real-data MLP and logistic regression analysis is explained in [README.md](README.md).

# Follow one account through the network

Start with [models.py](models.py). The `TemporalNetwork` class defines the **Artificial Neural Network (GRU)**. GRU stands for **Gated Recurrent Unit**. In PyTorch, `__init__` defines the layers and `forward` describes how a batch moves through them. The trained weights are saved locally in `models/gru.pt`. To see an account go through those layers, watch the [animated forward pass](assets/gru-network-unrolled.gif).

## 1. What question does the model answer?

Pick an active business account and a date. Using everything visible through that date, estimate the probability that its subscription will end without renewal in the next 30 days.

- **Features** are the facts available when the prediction is made.
- **Label** is the outcome observed later: one for cancellation within the horizon, zero for continued subscription through that horizon.
- **Prediction** is a probability. A risk of 0.20 means an estimated 20% chance of cancellation over the next 30 days.

For historical observations we can look forward to construct labels. At the final date in our dataset the next month has yet to be observed, so those accounts receive a score and no outcome label.

## 2. Where do the observations come from?

Open [the sample CSVs](examples/). Find an account in all three tables. `customers.csv` says who signed up, with the plan, segment, seats, monthly fee and signup date. `daily_usage.csv` records activity, including zero-usage days. `subscriptions.csv` records starts and cancellations. The account ID joins the tables and is excluded from model inputs.

In [1_generate_data.py](1_generate_data.py), the outer loop advances one day and PyTorch simulates the population together. `torch.rand` and `torch.randn` introduce random changes, while Poisson and binomial draws generate counts. Accounts differ in size, cadence and engagement. Hidden dissatisfaction and affinity influence the simulation. The models see only the observable signals. Similar accounts can still have different outcomes.

## 3. How does a date become a training example?

At the end of day 90, collect days 1 through 90 as inputs. Inspect days 91 through 120 to assign the label. An account must still be active on day 90 and the entire future horizon must be available. Predicting at the end of day 120 shifts both windows by 30 days.

`ChurnWindows` in [data.py](data.py) gathers the rows for each account and reference date. The default full batch has shape `[4096, 90, 11]`: up to 4,096 account-date examples, 90 days and 11 signals per day. The last batch can be smaller. The data loader gathers windows on demand so overlapping histories do not require permanent duplicate copies.

The same file constructs **58 summary indicators**. These include the latest values, means over 7, 30 and 90 days, weekly changes, the active-day fraction and account profile. See [the dictionary](DATA_DICTIONARY.md) or `summary_names()` for the order.

## 4. Why include days since last use?

If the account is active today, the counter is zero. If its last activity was ten days ago, the counter is ten. It is recalculated at every historical date. Two companies can have the same recency and different histories: five idle days may be routine for a weekly user and unusual for a daily user.

If no usage has been observed, `never_used` is one. The daily tensor uses days since signup as a proxy. The scoring CSV leaves the actual last usage date and recency blank in that case. Sessions, actions, seats, support and billing still provide context.

## 5. What numbers do the models receive?

A company with 80 seats may have many more sessions than one with three seats. The original CSV keeps the counts. In the tensor, `log1p(value)` compresses large values while preserving zero and the ordering. Weekly and monthly means are calculated in this transformed space. Standardization then puts the features on comparable scales:

```text
standardized value = (transformed value - training mean) / training standard deviation
```

Validation, test and final scoring all reuse the training statistics. Fitting them on the whole year would let future activity influence the earlier inputs.

## 6. What is the difference between the models?

**Logistic Regression** receives 58 indicators. Its `nn.Linear(58, 1)` layer takes a weighted sum and adds an intercept. A sigmoid maps a logit to a probability. This is binary classification. The project also fits a calibration transformation on validation scores before reporting probabilities.

```text
logit = weight_1 × feature_1 + … + weight_58 × feature_58 + bias
uncalibrated probability = sigmoid(logit)
```

The **Artificial Neural Network (GRU)** processes the observations in order. Each day, learned gates control how the previous hidden state contributes to the next one. The first layer reads 11 daily values. The second reads the first layer's state and updates its own memory. At day 90, `memory[-1]` has 128 values per account. `torch.cat` joins them with the 58 summary indicators. The resulting 186 values feed a dense layer with ReLU, then one output neuron.

| Layer | Units | Trainable parameters |
|---|---:|---:|
| First GRU | 128 recurrent units | 54,144 |
| Second GRU | 128 recurrent units | 99,072 |
| Dense | 128 neurons | 23,936 |
| Output | 1 neuron | 129 |
| **Total** | | **177,281** |

A unit processes information. A parameter is a learned number, such as a weight or bias. For a GRU layer with input width `d` and hidden width `h`, PyTorch learns `3hd + 3h² + 6h` parameters. There are three transformations, each with input weights, recurrent weights and two bias vectors. In layer one, `d = 11` and `h = 128`. In layer two, both widths are 128. The dense layer adds `186 × 128 + 128` parameters, and the output adds `128 + 1`. The same recurrent weights are reused across all 90 days. Logistic Regression has just `58 + 1 = 59` parameters.

The training script counts the actual parameters at runtime, including when you change the architecture. The comparison evaluates the whole model: both the temporal input and the nonlinear prediction head differ from the baseline.

## 7. How does the network learn?

Read the loop in [3_train_models.py](3_train_models.py). One **batch** is a group of examples processed together; an **epoch** is one pass through the training examples.

1. `zero_grad` clears gradients from the previous batch.
2. The forward pass produces one logit per account. A logit can take any real value.
3. `BCEWithLogitsLoss` compares logits with labels using a numerically stable binary loss. Positive examples receive extra weight because cancellations are rare.
4. `backward()` computes gradients. For the GRU, backpropagation follows the sequence of hidden states through time.
5. The script clips gradients and `AdamW` updates the weights. Dropout operates during training and is disabled by `model.eval()` during evaluation.

More epochs can improve training loss even after validation quality stalls. The script restores the best validation epoch. Class weighting inflates the probability scale, so validation logits are also used to fit a monotonic calibration. That fit runs until the mean predicted risk matches the churn observed in validation. `autocast` and `GradScaler` support optional mixed precision. The measured run used float32 with supported TF32 operations enabled.

## 8. Why split the year into three periods?

Training fits weights. Validation selects epochs, compares candidates, fits calibration and chooses an alert threshold by F1. The later test period evaluates those decisions. The 30-day label horizon must end before the next split's reference dates begin. One year leaves four training dates, one validation date and two test dates, so a small difference between models could change in another period.

The same company can appear at several dates. This measures future churn risk for an existing customer base. Repeated observations are correlated, and these results do not establish performance on entirely unseen companies.

## 9. What should I look for in the output?

Each training line shows the model, epoch, training loss, validation AP and runtime. A lower weighted loss means the model better fits that training objective. To judge ranking and probabilities on later dates, read the [measured results](RESULTS_EXPLAINED.md).

- **Average precision (AP)** summarizes how well the model ranks cancellations. At 5% churn, a constant-risk score has AP of 0.05. AP measures ranking quality and has a different meaning from accuracy.
- **ROC AUC** measures how often a positive example ranks above a negative one. **Brier score** and **log loss** measure probability error. Lower values are better for both error metrics.
- **Recall** is the fraction of actual cancellations flagged. **Precision** is the fraction of alerts followed by cancellation. Both depend on the threshold. A threshold below 50% can be appropriate when cancellations are rare. Raising more alerts increases recall, so compare models at the same number of alerts.
- **Confidence interval** shows how much the AP difference moves when we resample accounts. If it includes zero, the test does not separate the models.
- **Top 100** measures what a team with a fixed review budget might find each date. To estimate how many cancellations an offer could prevent, the team would need to test an intervention.

In the dashboard, observed signals describe usage, such as a recent drop in core actions. They are descriptive flags rather than a mathematical attribution of each model decision.

## 10. Did the GPU do the work?

Open `results/gpu_gru.csv` for sampled utilization, memory, temperature and power. [The benchmark](examples/benchmark.json) compares the same resident batch and model on CPU and GPU. It excludes dataset generation and CSV parsing. A single peak of 100% and the run-wide mean describe different aspects of utilization.

At float32 precision, 177,281 parameters occupy about **0.68 MiB**. The full dense history occupies about **1.8 GiB**. Training also holds activations for 90 time steps, gradients and optimizer state. These allocations explain why a relatively small model can use several gigabytes of graphics memory. Reduce batch size when memory is tight.

On the tested laptop, Task Manager lists the NVIDIA card as GPU 1. PyTorch lists it as `cuda:0` because its list only contains CUDA devices. The measured Windows / Python 3.15 run used the native PyTorch GRU on CUDA after the cuDNN path crashed at shutdown.

## A reading order

1. Watch the animation. Each recurrent circle shows one sampled unit. Brightness follows the magnitude of its actual state, the loop around each GRU layer shows recurrence, and pulses illustrate flow. The lower panels unroll the 90 days and open up the gates.
2. Trace one account through the three [sample CSVs](examples/).
3. Read [configuration.py](configuration.py), [models.py](models.py) and the [training loop](3_train_models.py).
4. Compare the candidates in [EXPERIMENT.md](EXPERIMENT.md). Return to [data.py](data.py) to see precisely which observations were available on each date.

To check your understanding, explain why the cancellation date is a valid source for the label but would leak the answer as an input. Then explain how a model can flag more cancellations while keeping almost the same precision among its alerts.
