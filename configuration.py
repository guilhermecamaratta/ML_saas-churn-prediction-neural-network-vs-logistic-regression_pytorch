"""Shared experiment settings, model names, feature columns and paths."""

from pathlib import Path

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"
CACHE = ROOT / "cache"
MODELS = ROOT / "models"
RESULTS = ROOT / "results"

SEED = 42
CUSTOMERS = 120_000
DAYS = 365
WINDOW = 90
HORIZON = 30
STRIDE = 30

# Internal identifiers keep filenames short. Use full model names in reports
# so readers can tell the baseline and the neural network apart.
MODEL_NAMES = {
    "logistic": "Logistic Regression",
    "gru": "Artificial Neural Network (GRU)",
}
GRU_DESCRIPTION = (
    "GRU stands for Gated Recurrent Unit. "
    "This recurrent artificial neural network processes sequences "
    "by carrying a hidden state from one day to the next."
)

# All training labels must mature before the first validation reference date.
# Leave the same gap between validation and test.
TRAIN_END = 224
VALIDATION_START = 225
VALIDATION_END = 284
TEST_START = 285

PLANS = ("essential", "professional", "enterprise")
SEGMENTS = ("agency", "consulting", "technology", "services")
USAGE_COLUMNS = (
    "active_users", "sessions", "core_actions", "usage_minutes",
    "features_used", "active_integrations", "tickets_opened",
    "tickets_resolved", "payment_failures", "days_since_last_use",
    "never_used",
)


def create_directories():
    for folder in (DATA, CACHE, MODELS, RESULTS):
        folder.mkdir(parents=True, exist_ok=True)
