"""Logistic Regression and the GRU Artificial Neural Network are independent candidates.

A Gated Recurrent Unit (GRU) carries a hidden state between observations.
Both models estimate the chance of cancellation in the next 30 days.
Both learn their weights by minimizing a loss with gradients.
"""

import sys

import torch
from torch import nn

# On Windows with Python 3.15, the cuDNN GRU crashed on process exit
# after backpropagation. Native PyTorch GRU operations passed the same test
# on CUDA, using the same project environment.
if sys.platform == "win32" and sys.version_info[:2] == (3, 15):
    torch.backends.cudnn.enabled = False


class LogisticRegression(nn.Module):
    """Logistic Regression learns one weight per indicator and one intercept."""

    def __init__(self, inputs, **_):
        super().__init__()
        # The shared factory also accepts settings specific to the recurrent network.
        # Only the number of input indicators determines this linear layer's shape.
        # With 58 inputs it learns 58 weights plus one bias: 59 parameters.
        self.output = nn.Linear(inputs, 1)

    def forward(self, sequence, summary):
        # summary shape: [accounts in the batch, 58 indicators].
        # Each output is a logit and can be any real number.
        # BCEWithLogitsLoss handles the sigmoid when computing training loss.
        # At prediction time calibration converts the logit into a probability.
        # squeeze(1) aligns the shape [batch, 1] with the labels shaped [batch].
        return self.output(summary).squeeze(1)


class TemporalNetwork(nn.Module):
    """A recurrent Artificial Neural Network built with Gated Recurrent Units.

    Read daily observations in order, then combine memory and account context.
    The default configuration uses 11 daily features and 58 summary indicators,
    two 128-unit GRU layers, a 128-neuron dense layer and one output.
    That adds up to 177,281 trainable weights and biases.

    A GRU layer with input width d and hidden width h learns 3*h*d + 3*h*h + 6*h parameters.
    The factor of three counts the reset, update and candidate transformations.
    Each transformation has two bias vectors in PyTorch.
    The same learned parameters are used at every time step,
    so reading 90 days does not multiply the parameter count by 90.
    """

    def __init__(self, inputs, daily_features, hidden_size=128, layers=2):
        super().__init__()
        # Each GRU unit carries one component of the hidden state.
        # batch_first=True orders the dimensions as [batch, days, features].
        # hidden_size sets the width of that memory.
        self.memory = nn.GRU(daily_features, hidden_size, num_layers=layers,
                             batch_first=True, dropout=0.15 if layers > 1 else 0.)
        self.output = nn.Sequential(
            nn.Linear(hidden_size + inputs, 128),
            nn.ReLU(),
            nn.Dropout(0.15),
            nn.Linear(128, 1),
        )

    def forward(self, sequence, summary):
        # sequence shape: [batch, 90 days, 11 daily features].
        # The second return value contains the final hidden state of each recurrent layer.
        _, memory = self.memory(sequence)
        # memory shape: [layers, batch, hidden units]. Take the last layer
        # after day 90 and add the account's summary indicators.
        context = torch.cat([memory[-1], summary], dim=1)
        return self.output(context).squeeze(1)


def create_model(name, inputs, daily_features, hidden_size=128, layers=2):
    cls = LogisticRegression if name == "logistic" else TemporalNetwork
    if name not in ("logistic", "gru"):
        raise ValueError(f"Unknown model: {name}")
    return cls(inputs=inputs, daily_features=daily_features,
                  hidden_size=hidden_size, layers=layers)


def describe_model(model):
    """Count the actual trainable parameters for the chosen configuration."""
    if isinstance(model, LogisticRegression):
        parts = [{"part": "linear_output", "units": 1,
                   "parameters": sum(p.numel() for p in model.parameters())}]
    else:
        parts = []
        for layer in range(model.memory.num_layers):
            names = (f"weight_ih_l{layer}", f"weight_hh_l{layer}",
                     f"bias_ih_l{layer}", f"bias_hh_l{layer}")
            parts.append({"part": f"gru_layer_{layer + 1}", "units": model.memory.hidden_size,
                           "parameters": sum(getattr(model.memory, n).numel() for n in names)})
        for name, layer in model.output.named_children():
            if isinstance(layer, nn.Linear):
                parts.append({"part": f"dense_{name}", "units": layer.out_features,
                               "parameters": sum(p.numel() for p in layer.parameters())})
    return {"trainable_parameters": sum(p.numel() for p in model.parameters() if p.requires_grad),
            "parts": parts}
