"""Small made-up estimators."""

import os
import time

import numpy as np
from sklearn.base import BaseEstimator, RegressorMixin, TransformerMixin
from sklearn.tree import DecisionTreeRegressor

from rehone import Resume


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


class Scripted(RegressorMixin, BaseEstimator):
    """A model whose score is known: `final` at full length, `early` before.

    Keeps the rows it was trained on.
    """

    def __init__(self, final=0.0, early=None, length=30, fail=False, wait=0,
                 n_jobs=None):
        self.final = final
        self.early = early
        self.length = length
        self.fail = fail
        self.wait = wait
        self.n_jobs = n_jobs

    def fit(self, X, y, previous=None):
        if self.fail:
            raise RuntimeError(f"told to fail at {self.final}")
        time.sleep(self.wait)
        self.steps_ = self.length + (previous.steps_ if previous else 0)
        self.X_, self.y_ = X, y
        self.n_jobs_, self.process_ = self.n_jobs, os.getpid()
        return self

    def predict(self, X):
        return np.zeros(len(X))

    def score(self, X, y):
        whole = self.early is None or self.steps_ >= FULL
        return self.final if whole else self.early


FULL = 30  # the length at which `Scripted` scores `final`
SCRIPTED = Resume(length="length", argument="previous")


class RowEditor(TransformerMixin, BaseEstimator):
    """Adds 1 to every row in place, in `fit` and in `transform`."""

    def fit(self, X, y=None):
        self.transform(X)
        return self

    def transform(self, X):
        for row in X:
            row[0] += 1
        return X

    def __sklearn_is_fitted__(self):
        return True


def rows_of(kind, values):
    """Rows of one number each, as a list or as an array of objects."""
    rows = [[float(value)] for value in values]
    if kind == "list":
        return rows
    array = np.empty(len(rows), dtype=object)
    array[:] = rows
    return array
