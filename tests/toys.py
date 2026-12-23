"""Small made-up estimators."""

import numpy as np
from sklearn.base import BaseEstimator, RegressorMixin, TransformerMixin
from sklearn.tree import DecisionTreeRegressor


class MadeUpBooster(RegressorMixin, BaseEstimator):
    """A boosting library rehone has never heard of."""

    log = []  # rounds trained by each `fit`, over all instances

    def __init__(self, rounds=60, early_stopping=None):
        self.rounds = rounds
        self.early_stopping = early_stopping

    def fit(self, X, y, previous=None):
        self.trees_ = [] if previous is None else list(previous.trees_)
        rounds = 100 if self.rounds is None else self.rounds
        self.log.append(rounds)
        for _ in range(rounds):
            tree = DecisionTreeRegressor(max_depth=2, random_state=0)
            self.trees_.append(tree.fit(X, y - self.predict(X)))
        return self

    def predict(self, X):
        return sum((0.1 * tree.predict(X) for tree in self.trees_),
                   np.zeros(len(X)))


class OwnAdapter:
    """A user's own adapter object for `MadeUpBooster`."""

    def __init__(self, length=None):
        self.length = length

    def full_length(self, model):
        return self.length

    def fit_to(self, model, previous, done, step, X, y):
        fitted = MadeUpBooster(step - done).fit(X, y, previous=previous)
        fitted.calls = getattr(previous, "calls", []) + [(done, step)]
        return fitted


class ManyEpochs(RegressorMixin, BaseEstimator):
    """Like skorch: `partial_fit` trains `max_epochs` epochs."""

    def __init__(self, max_epochs=5):
        self.max_epochs = max_epochs

    def fit(self, X, y):
        self.fitted_with_ = "fit"
        return self

    def partial_fit(self, X, y):
        raise AssertionError("partial_fit must not be used")

    def predict(self, X):
        return np.zeros(len(X))


class CountingScaler(TransformerMixin, BaseEstimator):
    """Records the number of rows of every `fit`, over all instances."""

    log = []

    def fit(self, X, y=None):
        self.log.append(len(X))
        self.mean_ = np.mean(X, axis=0)
        return self

    def transform(self, X):
        return X - self.mean_
