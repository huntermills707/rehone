"""The two models and what is searched. The net's module must be in a file like this one,
so that it can come back from Ray's processes."""

import torch
from optuna.distributions import FloatDistribution, IntDistribution
from skorch import NeuralNetClassifier, NeuralNetRegressor
from torch import nn

LENGTH = {"lightgbm": 300, "net": 30}  # trees, or epochs
SPACES = {
    "lightgbm": {
        "learning_rate": FloatDistribution(0.01, 0.3, log=True),
        "num_leaves": IntDistribution(4, 256, log=True),
        "min_child_samples": IntDistribution(2, 200, log=True),
        "reg_alpha": FloatDistribution(1e-6, 100.0, log=True),
        "reg_lambda": FloatDistribution(1e-6, 100.0, log=True),
        "subsample": FloatDistribution(0.3, 1.0),
        "colsample_bytree": FloatDistribution(0.3, 1.0),
    },
    "net": {
        "lr": FloatDistribution(1e-4, 3e-2, log=True),
        "module__width": IntDistribution(8, 256, log=True),
        "module__dropout": FloatDistribution(0.0, 0.5),
        "optimizer__weight_decay": FloatDistribution(1e-4, 1.0, log=True),
        "batch_size": IntDistribution(64, 512, log=True),
    },
}
# LightGBM's own defaults, and one ordinary config for the net
DEFAULTS = {
    "lightgbm": {"n_estimators": 100},
    "net": {"lr": 1e-3, "module__width": 64, "module__dropout": 0.0,
            "optimizer__weight_decay": 0.01, "batch_size": 128},
}


class Net(nn.Module):
    """Two hidden layers. The same seed gives every config the same random draws."""

    def __init__(self, inputs, classify, seed, width=64, dropout=0.0):
        super().__init__()
        torch.manual_seed(seed)
        self.layers = nn.Sequential(
            nn.Linear(inputs, width), nn.ReLU(), nn.Dropout(dropout),
            nn.Linear(width, width), nn.ReLU(), nn.Dropout(dropout),
            nn.Linear(width, 2 if classify else 1),
            *([nn.Softmax(dim=-1)] if classify else []))

    def forward(self, X):
        return self.layers(X)


def make(model, classify, inputs, seed):
    """The estimator to search, on one CPU."""
    if model == "lightgbm":
        from lightgbm import LGBMClassifier, LGBMRegressor

        # Without `subsample_freq`, `subsample` would do nothing
        return (LGBMClassifier if classify else LGBMRegressor)(
            n_estimators=LENGTH[model], subsample_freq=1, random_state=seed,
            n_jobs=1, verbosity=-1)
    return (NeuralNetClassifier if classify else NeuralNetRegressor)(
        Net, module__inputs=inputs, module__classify=classify, module__seed=seed,
        max_epochs=LENGTH[model], optimizer=torch.optim.AdamW,
        iterator_train__shuffle=True, train_split=None, verbose=0)
