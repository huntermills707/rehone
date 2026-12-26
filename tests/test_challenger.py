"""Comparing the best model of a search with an incumbent."""

import pickle

import numpy as np
import pytest
from optuna.distributions import FloatDistribution as Float
from sklearn.base import clone
from sklearn.linear_model import Ridge
from test_modes import fit as fit_mode
from test_modes import session
from test_trials import wait_for
from toys import SCRIPTED, Scripted

from rehone import CVSearch, HoldoutSearch, RayConfig

X, Y = np.zeros((50, 2)), np.zeros(50)
SPACE = {"final": Float(0, 1)}

pytestmark = [pytest.mark.usefixtures("store"),
              pytest.mark.filterwarnings("ignore")]


def fit(kind=HoldoutSearch, model=None, space=SPACE, X=X, y=Y, **options):
    options = {"n_trials": 2, "random_state": 0,
               "ray_config": RayConfig(storage_path="ray"), **options}
    if model is None and kind is HoldoutSearch:
        options["steps"] = SCRIPTED
    return kind(model or Scripted(), space, **options).fit(X, y)


# Keeping the training data

@pytest.mark.parametrize("kind", [HoldoutSearch, CVSearch])
def test_pickle_leaves_the_data_out(ray_cluster, kind):
    X = np.random.default_rng(0).normal(size=(250_000, 5))  # 10 MB
    y = X[:, 0]
    search = fit(kind, Ridge(), {"alpha": Float(0.1, 1)}, X, y)
    text = pickle.dumps(search)
    # A cross-validated search has no splits in it either
    assert len(text) < 100_000
    restored = pickle.loads(text)
    assert not hasattr(restored, "_task")
    assert restored.best_params_ == search.best_params_
    assert restored.best_estimator_.coef_.shape == (5,)
    # The search in use still has it, and not a copy
    assert search._task.X is X and search._task.y is y

    unfitted = clone(search)
    assert not hasattr(unfitted, "_task")
    assert not hasattr(unfitted, "run_id_")
    assert unfitted.get_params()["n_trials"] == 2


def test_unfitted_search_can_be_pickled():
    search = HoldoutSearch(Scripted(), SPACE, n_trials=7)
    assert pickle.loads(pickle.dumps(search)).n_trials == 7


def test_second_fit_replaces_everything(ray_cluster):
    parent = session(0.5)
    search = fit_mode("greedy", [parent], n_seeds=1)
    assert search._earlier.run_id == parent
    assert search._earlier.best == {"final": 0.5}
    others = np.ones((30, 2)), np.ones(30)
    search.set_params(mode="fresh", parents=(), n_trials=1).fit(*others)
    assert search._earlier is None
    assert search._task.X is others[0] and search._task.y is others[1]


def test_ray_keeps_no_data(ray_cluster):
    def used():
        return (ray_cluster.cluster_resources()["object_store_memory"]
                - ray_cluster.available_resources()["object_store_memory"])

    before = used()
    X = np.random.default_rng(0).normal(size=(1_250_000, 5))  # 50 MB
    search = fit(model=Ridge(), space={"alpha": Float(0.1, 1)}, X=X, y=X[:, 0])
    assert search._task.X is X
    wait_for(lambda: used() - before < 10e6)
