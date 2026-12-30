"""Search for a PyTorch net, and stop poor configs after a few epochs.

Needs skorch and "torch<2.16": skorch 1.4.0 can't load what it saves with 2.16.
"""

import numpy as np
from my_nets import Net  # the file next to this one
from optuna.distributions import FloatDistribution, IntDistribution
from skorch import NeuralNetClassifier

from rehone import HoldoutSearch

rng = np.random.default_rng(0)
X = rng.normal(size=(3000, 10)).astype("float32")  # what torch expects
y = (X[:, 0] * X[:, 1] + X[:, 2] > 0).astype("int64")  # classes 0 and 1
# Held back: the last rows. The search also scores configs on the last 20% of the
# others. So shuffle your rows first, or sort them by time if they have one.
X_train, y_train, X_test, y_test = X[:2500], y[:2500], X[2500:], y[2500:]

# train_split=None: skorch would hold back 20% of the rows for itself
net = NeuralNetClassifier(Net, module__inputs=X.shape[1], max_epochs=30,
                          train_split=None, verbose=0)
space = {"lr": FloatDistribution(0.001, 0.5, log=True),
         "module__width": IntDistribution(8, 64)}

# Trials are compared after 3, 9 and 27 epochs. Few trials, to be quick: use 30
# or more on your data.
search = HoldoutSearch(net, space, n_trials=12, grace_period=3)
search.fit(X_train, y_train)

print("\nEpochs and result of each trial:")
for config, epochs, outcome in zip(search.cv_results_["params"],
                                   search.cv_results_["steps"],
                                   search.cv_results_["outcome"]):
    print(f"  {epochs:2.0f}  {outcome:9}  {config}")
print("Best config:", search.best_params_)
print("On the rows held back: "
      f"{search.best_estimator_.score(X_test, y_test):.3f}")
