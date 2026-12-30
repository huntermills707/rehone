"""Stop poor configs early with a library that rehone doesn't know."""

import numpy as np
from optuna.distributions import FloatDistribution, IntDistribution
from sklearn.base import BaseEstimator, RegressorMixin
from sklearn.datasets import make_friedman1
from sklearn.tree import DecisionTreeRegressor

from rehone import HoldoutSearch, Resume, check_steps


class SmallBooster(RegressorMixin, BaseEstimator):
    """Stands in for your library. Its `fit` can continue an earlier model."""

    def __init__(self, rounds=60, learning_rate=0.1, max_depth=2):
        self.rounds = rounds
        self.learning_rate = learning_rate
        self.max_depth = max_depth

    def fit(self, X, y, previous=None):
        self.trees_ = [] if previous is None else list(previous.trees_)
        for _ in range(self.rounds):
            tree = DecisionTreeRegressor(max_depth=self.max_depth, random_state=0)
            self.trees_.append(tree.fit(X, y - self.predict(X)))
        return self

    def predict(self, X):
        return sum((self.learning_rate * tree.predict(X) for tree in self.trees_),
                   np.zeros(len(X)))


X, y = make_friedman1(n_samples=1500, noise=1.0, random_state=0)
# Held back: the last rows. The search also scores configs on the last 20% of the
# others. So shuffle your rows first, or sort them by time if they have one.
X_train, y_train, X_test, y_test = X[:1200], y[:1200], X[1200:], y[1200:]

# `rounds` says how long to train, and `fit(previous=...)` takes the model to
# continue from
steps = Resume(length="rounds", argument="previous")

# Before searching: does training in chunks give the same model as in one go?
check = check_steps(SmallBooster(), X_train, y_train, steps=steps,
                    count=lambda model: len(model.trees_))
print(check)
assert check.predictions_match and check.steps_match

# Few trials, to be quick: use 30 or more on your data
search = HoldoutSearch(SmallBooster(),
                       {"learning_rate": FloatDistribution(0.01, 0.5, log=True),
                        "max_depth": IntDistribution(1, 5)},
                       steps=steps, n_trials=12)
search.fit(X_train, y_train)

print("\nRounds trained in each trial:",
      " ".join(f"{rounds:.0f}" for rounds in search.cv_results_["steps"]))
print("Best config:", search.best_params_)
print("R² on the rows held back: "
      f"{search.best_estimator_.score(X_test, y_test):.3f}")
