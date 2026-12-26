"""Small nets for skorch. In a file, as skorch pickles classes by name."""

import time

import torch
from skorch import NeuralNetClassifier
from skorch.callbacks import Callback, Checkpoint
from torch import nn


class Net(nn.Module):
    """Two layers for 2 classes. Every new one starts from the same weights."""

    def __init__(self, inputs=10, width=8, classes=2, dropout=0.0):
        super().__init__()
        if width < 1:
            raise ValueError("no width")
        torch.manual_seed(0)
        self.layers = nn.Sequential(
            nn.Linear(inputs, width), nn.ReLU(), nn.Dropout(dropout),
            nn.Linear(width, classes), nn.Softmax(dim=-1))

    def forward(self, X):
        return self.layers(X.float())


class Decay(Callback):
    """Lowers the learning rate towards the net's `max_epochs`."""

    def on_epoch_begin(self, net, **kwargs):
        left = 1 - (len(net.history) - 1) / net.max_epochs
        net.optimizer_.param_groups[0]["lr"] = net.lr * left


class SeenLength(Callback):
    """Notes the net's `max_epochs` whenever it is told something."""

    def on_train_begin(self, net, **kwargs):
        self.seen_ = {net.max_epochs}

    def on_epoch_end(self, net, **kwargs):
        self.seen_.add(net.max_epochs)

    on_train_end = on_epoch_end


class StopAfter(Callback):
    """Stops a net as skorch's `EarlyStopping` does."""

    def __init__(self, epochs=2):
        self.epochs = epochs

    def on_epoch_end(self, net, **kwargs):
        if len(net.history) >= self.epochs:
            raise KeyboardInterrupt


class KeepBest(Checkpoint):
    """Loads the best epoch from a file, and notes if that is the one that this
    net had."""

    def __init__(self, wait=0.0, load_best=True, **params):
        super().__init__(load_best=load_best, **params)
        self.wait = wait

    def on_epoch_end(self, net, **kwargs):
        time.sleep(self.wait)
        if net.history[-1, "valid_loss_best"]:
            self.best_ = weights(net)
        super().on_epoch_end(net, **kwargs)

    def on_train_end(self, net, **kwargs):
        last = weights(net)
        super().on_train_end(net, **kwargs)
        self.own_ = torch.equal(weights(net), self.best_)
        self.changed_ = not torch.equal(weights(net), last)


def weights(net):
    return torch.cat([p.detach().flatten().clone()
                      for p in net.module_.parameters()])


class OwnFit(NeuralNetClassifier):
    """Prepares the data before it trains."""

    def fit(self, X, y, **params):
        self.scale_ = 100
        return super().fit(X / self.scale_, y, **params)


def net(module=Net, **params):
    return NeuralNetClassifier(module, **{
        "max_epochs": 12, "lr": 0.1, "train_split": None, "verbose": 0,
        **params})


def epochs(fitted):
    return len(fitted.history)
