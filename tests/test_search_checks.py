"""Mistakes that `fit` finds before Ray starts or anything is recorded."""

import inspect
import re
import subprocess
import sys
import warnings
from pathlib import Path

import numpy as np
import pytest
from mlflow.tracking import MlflowClient
from optuna.distributions import CategoricalDistribution as Choice
from optuna.distributions import FloatDistribution as Float
from optuna.distributions import IntDistribution as Int
from sklearn.base import clone
from sklearn.cluster import KMeans
from sklearn.linear_model import SGDClassifier
from sklearn.model_selection import GroupShuffleSplit, KFold, PredefinedSplit
from sklearn.preprocessing import StandardScaler
from test_sessions import TrialRecord, record
from toys import SCRIPTED, Scripted

from rehone import (
    CVSearch, HoldoutSearch, MLflowConfig, StepTrainingWarning, _locations,
)

X, Y = np.zeros((40, 2)), np.arange(40) % 2
SPACE = {"final": Float(0, 1)}


class RayStarted(Exception):
    pass


@pytest.fixture(autouse=True)
def nothing_starts(monkeypatch, store):
    def refuse(config):
        raise RayStarted

    monkeypatch.setattr(_locations, "connect", refuse)


def search(estimator=None, space=SPACE, **options):
    return HoldoutSearch(estimator or Scripted(), space,
                         **{"steps": SCRIPTED, **options})


def test_a_good_search_gets_as_far_as_ray():
    with pytest.raises(RayStarted):
        search().fit(X, Y)


@pytest.mark.parametrize("options, message", [
    ({"n_trials": 0}, "n_trials .*0"),
    ({"n_trials": 2.5}, "n_trials .*2.5"),
    ({"n_startup_trials": -1}, "n_startup_trials .*-1"),
    ({"max_concurrent_trials": 0}, "max_concurrent_trials .*0"),
    ({"max_iter": 0}, "max_iter .*0"),
    ({"grace_period": 0}, "grace_period .*0"),
    ({"reduction_factor": 1}, "reduction_factor .*1"),
    ({"reduction_factor": 2.5}, "reduction_factor .*2.5"),
    ({"random_state": np.random.RandomState(0)}, "random_state"),
    ({"random_state": -1}, "random_state .*-1"),
    ({"verbose": -1}, "verbose .*-1"),
    ({"verbose": 3}, "verbose .*3"),
    ({"verbose": 1.0}, "verbose .*1.0"),
    ({"verbose": None}, "verbose .*None"),
    ({"validation": 1.5}, "validation .*1.5"),
    ({"validation": KFold(5)}, "exactly one split"),
    ({"validation": PredefinedSplit(np.zeros(40))}, "no training rows"),
    ({"validation": GroupShuffleSplit(n_splits=1)}, "groups"),
    ({"scoring": "no-such-scorer"}, "no-such-scorer"),
    ({"scoring": ["r2", "max_error"]}, "one scorer"),
    ({"space": {}}, "empty"),
    ({"space": {"wrong": Float(0, 1)}}, "wrong"),
    ({"space": {"final": [0, 1]}}, r"'final' .*\[0, 1\]"),
    ({"space": {"final": Choice([1, StandardScaler()])}},
     r"StandardScaler\(\) of 'final'"),
])
@pytest.mark.filterwarnings("ignore:Choices for a categorical")
def test_errors(options, message):
    with pytest.raises(ValueError, match=message):
        search(**options).fit(X, Y)


def test_verbose_of_a_cross_validated_search():
    with pytest.raises(ValueError, match="verbose .*3"):
        CVSearch(Scripted(), SPACE, verbose=3).fit(X, Y)


def test_groups():
    with pytest.raises(ValueError, match="39 labels for 40 rows"):
        search(validation=GroupShuffleSplit(n_splits=1)).fit(
            X, Y, groups=np.zeros(39))
    with pytest.raises(ValueError, match="GroupShuffleSplit"):
        search().fit(X, Y, groups=np.zeros(40))


def test_different_numbers_of_rows():
    with pytest.raises(ValueError, match="inconsistent"):
        search().fit(X, Y[:39])


def test_early_stopping_on_the_model():
    model = SGDClassifier(early_stopping=True)
    with pytest.raises(ValueError, match="early stopping"):
        search(model, {"alpha": Float(0.1, 1)}, steps=None).fit(X, Y)


def test_only_the_searched_length_counts():
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        with pytest.raises(RayStarted):
            search(Scripted(length=2000), {"length": Int(100, 500)}).fit(X, Y)
        with pytest.raises(StepTrainingWarning, match="shortens"):
            search(Scripted(length=2000)).fit(X, Y)


@pytest.fixture
def parent(store):
    """An earlier session with one completed trial."""
    return record(trials=[TrialRecord({"final": 0.5}, [(30, 1)], True,
                                      "completed")],
                  **{"rehone.model_type": "toys.Scripted"})


@pytest.mark.parametrize("options, message", [
    ({"mode": "hot"}, "fresh, warm, greedy, got 'hot'"),
    ({"mode": "warm"}, "'warm' needs parents"),
    ({"mode": "greedy", "parents": []}, "'greedy' needs parents"),
    ({"parents": ["PARENT"]}, "'fresh' uses no parents"),
    ({"mode": "warm", "parents": "PARENT"}, "must be a list"),
    ({"mode": "warm", "parents": {"PARENT"}}, "must be a list"),
    ({"mode": "warm", "parents": None}, "must be a list"),
    ({"mode": "warm", "parents": [7]}, "must be a list"),
    ({"mode": "warm", "parents": ["PARENT"], "n_seeds": 5, "n_trials": 4},
     "n_seeds=5 .*n_trials=4"),
    ({"mode": "greedy", "parents": ["PARENT"], "n_seeds": 0}, "n_seeds .*0"),
    ({"mode": "greedy", "parents": ["PARENT"], "n_trials": 0}, "n_trials .*0"),
    ({"mode": "greedy", "parents": ["PARENT", "0" * 32]},
     "'0{32}' does not exist.*sqlite"),
    ({"mode": "greedy", "parents": ["PARENT"], "space": {"final": Float(2, 3)}},
     "No earlier config"),
    ({"mode": "warm", "parents": ["PARENT"], "space": {"final": Float(2, 3)}},
     "No earlier config"),
])
def test_mistakes_with_parents(options, message, parent):
    options = {name: type(value)(parent if v == "PARENT" else v for v in value)
               if isinstance(value, (list, set)) else value
               for name, value in options.items()}
    runs = len(MlflowClient().search_runs(["0"]))
    with pytest.raises(ValueError, match=message):
        search(**options).fit(X, Y)
    assert len(MlflowClient().search_runs(["0"])) == runs


def test_parents_are_read_before_ray_starts(parent):
    for parents in ([parent], (parent,), np.array([parent])):
        with pytest.raises(RayStarted):
            original = search(mode="greedy", parents=parents, n_seeds=1)
            clone(original).fit(X, Y)
    code = ("import sys; from rehone import _locations, _seeds; "
            "server = _locations.tracking(_locations.MLflowConfig()); "
            f"_seeds.read_parents(['{parent}'], server, 'x'); "
            "sys.exit('ray' in sys.modules)")
    assert subprocess.run([sys.executable, "-c", code]).returncode == 0


def test_get_set_and_clone():
    config = MLflowConfig("x")
    original = search(KMeans(3), n_trials=7, mlflow_config=config)
    original.best_score_ = 1.0
    copy = clone(original)
    assert copy.n_trials == 7
    assert copy.mlflow_config == config
    assert not hasattr(copy, "best_score_")
    assert copy.set_params(estimator__n_clusters=4).estimator.n_clusters == 4
    assert original.estimator.n_clusters == 3
    search(n_trials=-1)  # checked by `fit`
    assert not hasattr(copy, "predict")


@pytest.mark.parametrize("kind", [HoldoutSearch, CVSearch])
def test_documented_signature(kind):
    text = Path(__file__, "../../docs/api.md").resolve().read_text()
    block = re.search(kind.__name__ + r"\(\n(.*?)\n\)", text, re.S)[1]
    documented = dict(re.findall(r"^    (\w+)=(.*?),(?:\s|$)", block, re.M))
    parameters = inspect.signature(kind).parameters
    actual = {name: repr(p.default).replace("'", '"')
              for name, p in parameters.items() if p.default is not p.empty}
    assert documented == actual
