"""Mistakes that a cross-validated search finds before Ray starts or anything
is recorded."""

import numpy as np
import pytest
from mlflow.tracking import MlflowClient
from numpy.testing import assert_array_equal
from optuna.distributions import FloatDistribution as Float
from sklearn.base import clone
from sklearn.cluster import KMeans
from sklearn.linear_model import LogisticRegression, Ridge, SGDClassifier
from sklearn.model_selection import (
    GroupKFold, KFold, PredefinedSplit, StratifiedKFold,
)
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from test_boosters import lightgbm, xgboost
from test_search_checks import RayStarted, nothing_starts  # noqa: F401
from toys import Scripted

from rehone import CVSearch, MLflowConfig

X, Y = np.zeros((40, 2)), np.arange(40) % 2


def search(estimator=None, space=None, **options):
    return CVSearch(estimator or Scripted(),
                    {"final": Float(0, 1)} if space is None else space,
                    **options)


@pytest.fixture(autouse=True)
def nothing_recorded(nothing_starts):  # noqa: F811
    yield
    assert MlflowClient().search_runs(["0"]) == []


@pytest.mark.parametrize("options", [
    {}, {"cv": 2}, {"cv": np.int64(3)},
    {"estimator": SGDClassifier(early_stopping=True),
     "space": {"alpha": Float(0.1, 1)}},
])
def test_a_good_search_gets_as_far_as_ray(options):
    with pytest.raises(RayStarted):
        search(**options).fit(X, Y)


@pytest.mark.parametrize("options, message", [
    ({"n_trials": 0}, "n_trials .*0"),
    ({"n_startup_trials": -1}, "n_startup_trials .*-1"),
    ({"max_concurrent_trials": 0}, "max_concurrent_trials .*0"),
    ({"n_seeds": 0}, "n_seeds .*0"),
    ({"random_state": -1}, "random_state .*-1"),
    ({"cv": 1}, "n_splits=1"),
    ({"cv": []}, "gives no split"),
    ({"cv": [(np.arange(40), [])]}, "no validation rows"),
    ({"cv": PredefinedSplit(np.zeros(40))}, "no training rows"),
    ({"cv": GroupKFold(5)}, "groups"),
    ({"scoring": "no-such-scorer"}, "no-such-scorer"),
    ({"scoring": ["r2", "max_error"]}, "one scorer"),
    ({"space": {}}, "empty"),
    ({"space": {"wrong": Float(0, 1)}}, "wrong"),
    ({"mode": "warm"}, "'warm' needs parents"),
    ({"mode": "greedy", "parents": ["0" * 32]}, "does not exist"),
])
def test_errors(options, message):
    with pytest.raises(ValueError, match=message):
        search(**options).fit(X, Y)


@pytest.mark.parametrize("model, expected", [
    (Ridge(), KFold(5)), (LogisticRegression(), StratifiedKFold(5)),
    (make_pipeline(StandardScaler(), LogisticRegression()), StratifiedKFold(5)),
])
def test_default_folds_depend_on_the_model(model, expected):
    """Sorted labels, which a regressor may have too."""
    y = np.arange(40) // 25
    ours = CVSearch(model, {})._splits(X, y, None)
    for our_sides, their_sides in zip(ours, expected.split(X, y), strict=True):
        assert_array_equal(np.concatenate(our_sides),
                           np.concatenate(their_sides))


def test_groups():
    with pytest.raises(ValueError, match="cv=5 ignores groups.*GroupKFold"):
        search().fit(X, Y, groups=np.zeros(40))
    with pytest.raises(ValueError, match="39 labels for 40 rows"):
        search(cv=GroupKFold(5)).fit(X, Y, groups=np.zeros(39))


@pytest.mark.parametrize("in_pipeline", [False, True])
@pytest.mark.parametrize("make, name", [
    (xgboost, "early_stopping_rounds"), (lightgbm, "early_stopping_round")])
def test_early_stopping_that_needs_validation_rows(make, name, in_pipeline):
    model, parameter = make(**{name: 5}), "learning_rate"
    if in_pipeline:
        model = make_pipeline(StandardScaler(), model)
        parameter = f"{model.steps[-1][0]}__{parameter}"
    with pytest.raises(ValueError, match=f"{name}=5.*no validation rows"):
        search(model, {parameter: Float(0.1, 1)}).fit(X, Y)


def test_get_set_and_clone():
    config = MLflowConfig("x")
    original = search(KMeans(3), cv=7, mlflow_config=config)
    original.best_score_ = 1.0
    copy = clone(original)
    assert (copy.cv, copy.mlflow_config) == (7, config)
    assert not hasattr(copy, "best_score_")
    assert copy.set_params(estimator__n_clusters=4).estimator.n_clusters == 4
    assert original.estimator.n_clusters == 3
    assert not {"validation", "max_iter", "enable_pruning", "steps",
                "grace_period", "reduction_factor"} & set(copy.get_params())
    assert not hasattr(copy, "predict")
