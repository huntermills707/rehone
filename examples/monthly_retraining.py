"""Search once, then retrain every month on newer data."""

import numpy as np
from lightgbm import LGBMClassifier
from optuna.distributions import FloatDistribution, IntDistribution

from rehone import HoldoutSearch, find_sessions


def load_month(number):
    """Made-up data: what decides `y` shifts a little every month.

    Sort your own rows by time: a search scores configs on the last 20%.
    """
    rng = np.random.default_rng(number)
    X = rng.normal(size=(4000, 8))
    shift = 0.3 * number
    signal = np.cos(shift) * X[:, 0] + np.sin(shift) * X[:, 1] + X[:, 2] * X[:, 3]
    y = (signal + rng.normal(size=len(X)) > 0).astype(int)
    return X, y


model = LGBMClassifier(n_estimators=100, verbose=-1)
space = {"learning_rate": FloatDistribution(0.01, 0.3, log=True),
         "num_leaves": IntDistribution(4, 64)}

# Month 1: a new search. Few trials, to be quick: use 30 or more on your data.
# Only trials that completed can be reused later. By default, most are stopped
# early, so this search trains all of them to the end.
X, y = load_month(1)
fresh = HoldoutSearch(model, space, n_trials=10, enable_pruning=False)
fresh.fit(X, y)

# Month 2: retrain the 3 best configs on the new data, then try 5 new ones.
# Use more trials here too: a search learns from its results only after 10
# trials, the 3 included, and new configs before that are random.
# `find_sessions` lists the searches for this type of model, newest first. If you
# train it for several targets, give each a `data_label`, here and in the searches.
X, y = load_month(2)
warm = HoldoutSearch(model, space, mode="warm", n_seeds=3, n_trials=8,
                     parents=find_sessions(estimator=model)[:1])
warm.fit(X, y)

# Month 3: only retrain the 3 best configs of the last two sessions. The newest
# rows are held back, to compare models on rows that neither has seen.
X, y = load_month(3)
X_train, y_train, X_test, y_test = X[:3000], y[:3000], X[3000:], y[3000:]
greedy = HoldoutSearch(model, space, mode="greedy", n_seeds=3,
                       parents=find_sessions(estimator=model)[:2])
greedy.fit(X_train, y_train)

# Is the best config of month 3 better than that of month 2? Both are trained
# on the data of month 3. A smaller gain than `min_gain` may be chance.
result = greedy.challenger(X_test, y_test, min_gain=0.01)
to_deploy = result.estimator if result.is_better else result.incumbent

print("\nConfigs tried in month 3:")
for config, score in zip(greedy.cv_results_["params"],
                         greedy.cv_results_["mean_test_score"]):
    print(f"  {score:.3f}  {config}")
print(f"New config: {result.score:.3f}, earlier one: {result.incumbent_score:.3f}")
print("To deploy:", "the new config" if result.is_better else "the earlier config")
print("Its predictions:", to_deploy.predict(X_test[:5]))
