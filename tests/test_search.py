"""Whole searches on Ray."""

import re
import threading
import warnings

import numpy as np
import pandas as pd
import pytest
import scipy.sparse
from numpy.testing import assert_array_equal
from optuna.distributions import CategoricalDistribution as Choice
from optuna.distributions import FloatDistribution as Float
from optuna.distributions import IntDistribution as Int
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.ensemble import RandomForestClassifier
from sklearn.exceptions import FitFailedWarning
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression, SGDClassifier
from sklearn.model_selection import ShuffleSplit
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.utils.validation import check_is_fitted
from test_boosters import lightgbm, trees
from toys import SCRIPTED, Scripted

from rehone import HoldoutSearch, RayConfig, StepTrainingWarning

RNG = np.random.default_rng(0)
X = RNG.normal(size=(400, 3))
Y = (X[:, 0] > 0).astype(int)
SPACE = {"final": Float(0, 1)}
FIRST_FAILS = 2  # a seed whose first config has fail=True

pytestmark = pytest.mark.usefixtures("ray_cluster", "store")


def fit(estimator, space, X=X, y=Y, groups=None, **options):
    options = {"n_trials": 4, "random_state": 0,
               "ray_config": RayConfig(storage_path="ray"), **options}
    return HoldoutSearch(estimator, space, **options).fit(X, y, groups)


def scripted(space=SPACE, model=None, **options):
    return fit(model or Scripted(), space, **{"steps": SCRIPTED, **options})


def test_pipeline_with_lightgbm():
    model = Pipeline([("scale", EditsInput()),
                      ("model", lightgbm(n_estimators=40, n_jobs=None))])
    before, X_before = repr(model), X.copy()
    search = fit(model, {"model__num_leaves": Int(4, 16)},
                 scoring="neg_log_loss", resources_per_trial={"cpu": 2})
    best = search.best_estimator_
    assert trees(best["model"]) == 40
    assert best["model"].num_leaves == search.best_params_["model__num_leaves"]
    assert best["model"].n_jobs is None
    assert best["scale"].rows_ == 400
    assert len(best.predict(X[:7].copy())) == 7
    assert search.best_score_ < 0
    # What went in is as it was
    assert repr(model) == before
    with pytest.raises(Exception, match="not fitted"):
        check_is_fitted(model["model"])
    assert_array_equal(X, X_before)


class EditsInput(TransformerMixin, BaseEstimator):
    def fit(self, X, y=None):
        self.rows_ = len(X)
        X += 1
        return self

    def transform(self, X):
        X *= 2
        return X


def test_results():
    """A pruned trial has the highest score of all, but is not the best."""
    search = scripted({"early": Float(0, 1), "final": Float(0, 0.01)},
                      model=Scripted(length=60), n_trials=8,
                      max_concurrent_trials=1, grace_period=10)
    table = pd.DataFrame(search.cv_results_)
    assert len(table) == 8
    completed = table[table.outcome == "completed"]
    pruned = table[table.outcome == "pruned"]
    assert len(completed) + len(pruned) == 8 and len(pruned) and len(completed)
    assert pruned.last_score.max() > completed.last_score.max()
    assert pruned[["mean_test_score", "rank_test_score"]].isna().all(axis=None)
    assert set(pruned.steps) <= {10, 30}
    assert set(completed.steps) == {60}
    [best] = table[table.rank_test_score == 1].itertuples()
    assert best.params == search.best_params_
    assert best.mean_test_score == search.best_score_ == (
        completed.mean_test_score.max())
    assert best.Index == search.best_index_
    assert len(search.best_estimator_.X_) == 400
    assert search.best_estimator_.steps_ == 60


def test_grace_period_longer_than_max_iter():
    search = scripted(grace_period=50, max_iter=30)
    assert set(search.cv_results_["outcome"]) == {"completed"}


def test_random_forest_warns_once():
    with pytest.warns(StepTrainingWarning, match="pruning is disabled") as got:
        search = fit(RandomForestClassifier(5), {"max_depth": Int(1, 5)},
                     n_trials=6)
    [warning] = [w for w in got if w.category is StepTrainingWarning]
    assert warning.filename.endswith("test_search.py")
    assert set(search.cv_results_["outcome"]) == {"completed"}
    assert np.isnan(search.cv_results_["steps"]).all()


def test_warning_that_only_searched_configs_give():
    with pytest.warns(StepTrainingWarning, match="max_iter=30") as got:
        search = scripted({"length": Int(30, 90)}, max_iter=30)
    assert len([w for w in got if w.category is StepTrainingWarning]) == 1
    assert len({p["length"] for p in search.cv_results_["params"]}) > 2


def test_some_trials_fail():
    space = {"fail": Choice([True, False]), **SPACE}
    with pytest.warns(FitFailedWarning, match="told to fail") as got:
        search = scripted(space, n_trials=8)
    outcomes = search.cv_results_["outcome"]
    failed = (outcomes == "failed").sum()
    assert 0 < failed < 8
    [warning] = [w for w in got if w.category is FitFailedWarning]
    assert str(warning.message).startswith(f"{failed} of 8 trials failed")
    assert not search.best_params_["fail"]
    assert set(outcomes) == {"completed", "failed"} or "pruned" in outcomes


def test_best_index_when_the_first_trial_failed():
    with pytest.warns(FitFailedWarning):
        search = scripted({"fail": Choice([True, False]), **SPACE}, n_trials=8,
                          max_concurrent_trials=1, enable_pruning=False,
                          random_state=FIRST_FAILS)
    results, best = search.cv_results_, search.best_index_
    assert results["outcome"][0] == "failed"
    assert type(best) is int
    assert results["params"][best] == search.best_params_
    assert results["mean_test_score"][best] == search.best_score_
    assert results["rank_test_score"][best] == 1


def test_best_index_of_equal_trials_is_the_first():
    search = scripted({"n_jobs": Int(1, 100)}, enable_pruning=False)
    assert search.best_index_ == 0
    assert search.best_params_ == search.cv_results_["params"][0]


def test_quiet_by_default(capfd):
    scripted(n_trials=2)
    output = capfd.readouterr().out  # warnings of a slow Ray go to stderr
    assert "Ray storage path: " in output
    assert "trial_" not in output  # Ray's name of every trial
    assert "Trial status" not in output


@pytest.mark.parametrize("verbose", [np.int64(1), 2])
def test_progress_on_request(verbose, capfd):
    scripted(n_trials=2, verbose=verbose)
    output = capfd.readouterr().out
    assert len(re.findall(r"trial_\w+ started", output)) == 2
    assert len(re.findall(r"trial_\w+ completed", output)) == 2
    assert ("finished iteration" in output) == (verbose == 2)


def test_all_trials_fail():
    with pytest.raises(RuntimeError, match="(?s)4 of 4 failed.*told to fail"):
        scripted(model=Scripted(fail=True))


def test_request_no_machine_can_meet():
    with pytest.raises(ValueError, match="must reserve something"):
        scripted(resources_per_trial={"cpu": 0})
    for request in ({"cpu": 5}, {"cpu": 1, "gpu": 1}, {"CPU": 5},
                    {"cpu": -1}):
        with pytest.raises(ValueError, match="No machine"):
            scripted(resources_per_trial=request)


def test_numbers_from_numpy():
    one = np.int64(1)
    search = scripted(n_trials=np.int64(2), max_concurrent_trials=one,
                      resources_per_trial={"cpu": one})
    assert len(search.cv_results_["params"]) == 2


def test_less_than_one_cpu():
    search = scripted(resources_per_trial={"cpu": 0.5}, n_trials=2)
    assert search.best_estimator_.n_jobs_ == 1


def test_unseeded_splitter_gives_all_trials_the_same_rows():
    X = np.arange(40.0).reshape(-1, 1)
    search = scripted({"final": Choice([0.0])}, X=X, y=X[:, 0], n_trials=4,
                      validation=ShuffleSplit(n_splits=1), scoring=rows_used)
    scores = search.cv_results_["mean_test_score"]
    assert len(set(scores)) == 1


def rows_used(model, X, y):
    """A number that depends on the training and validation rows."""
    assert not set(X[:, 0]) & set(model.X_[:, 0])
    return float(np.sum(np.sqrt(X)) + 1000 * np.sum(np.sqrt(model.X_)))


@pytest.mark.parametrize("kind", ["frame", "sparse", "texts"])
def test_kinds_of_input(kind):
    data, model, name = {
        "frame": (pd.DataFrame(X, columns=list("abc"),
                               index=range(1000, 1400)),
                  LogisticRegression(), "C"),
        "sparse": (scipy.sparse.coo_matrix(X), LogisticRegression(), "C"),
        "texts": ([f"good {i}" if y else f"bad {i}" for i, y in enumerate(Y)],
                  make_pipeline(TfidfVectorizer(), LogisticRegression()),
                  "logisticregression__C"),
    }[kind]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", StepTrainingWarning)
        search = fit(model, {name: Float(0.1, 1)}, X=data, n_trials=2)
    assert search.best_score_ > 0.8
    if kind == "frame":
        assert list(search.best_estimator_.feature_names_in_) == list("abc")


def test_repeating_a_search():
    first, second = (
        fit(SGDClassifier(random_state=0), {"alpha": Float(1e-5, 1, log=True)},
            n_trials=6, n_startup_trials=3, max_concurrent_trials=1,
            max_iter=30) for _ in range(2))
    assert first.cv_results_["params"] == second.cv_results_["params"]
    assert first.best_params_ == second.best_params_
    assert first.best_score_ == second.best_score_


def test_from_another_thread():
    results = []
    thread = threading.Thread(
        target=lambda: results.append(scripted(n_trials=2)))
    thread.start()
    thread.join(60)
    assert results[0].best_score_ > 0
