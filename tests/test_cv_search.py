"""Whole cross-validated searches on Ray."""

import warnings

import numpy as np
import pandas as pd
import pytest
import scipy.sparse
from numpy.testing import assert_array_equal
from optuna.distributions import CategoricalDistribution as Choice
from optuna.distributions import FloatDistribution as Float
from optuna.distributions import IntDistribution as Int
from sklearn.base import BaseEstimator, clone
from sklearn.cluster import KMeans
from sklearn.ensemble import RandomForestClassifier
from sklearn.exceptions import FitFailedWarning, NotFittedError
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import (
    GroupKFold, ShuffleSplit, StratifiedKFold, cross_val_score,
)
from sklearn.multiclass import OneVsRestClassifier
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.svm import SVC
from sklearn.utils.validation import check_is_fitted
from test_boosters import lightgbm, trees
from test_search import EditsInput, rows_used
from toys import Scripted

from rehone import CVSearch, RayConfig, StepTrainingWarning

RNG = np.random.default_rng(0)
X = RNG.normal(size=(400, 3))
Y = (X[:, 0] + RNG.normal(size=400) > 0).astype(int)

pytestmark = pytest.mark.usefixtures("ray_cluster", "store")


def fit(estimator, space, X=X, y=Y, groups=None, **options):
    options = {"n_trials": 4, "random_state": 0,
               "ray_config": RayConfig(storage_path="ray"), **options}
    return CVSearch(estimator, space, **options).fit(X, y, groups)


def test_simplest(monkeypatch, tmp_path):
    """Only `n_trials` is set."""
    monkeypatch.setenv("RAY_STORAGE", str(tmp_path / "ray"))
    model = RandomForestClassifier(20)
    with warnings.catch_warnings():
        warnings.simplefilter("error", StepTrainingWarning)
        search = CVSearch(model, {"max_depth": Int(1, 5)}, n_trials=4)
        assert search.fit(X, Y) is search
    assert len(search.cv_results_["params"]) == 4
    assert "split4_test_score" in search.cv_results_
    assert "split5_test_score" not in search.cv_results_
    assert len(search.best_estimator_.predict(X[:7])) == 7
    assert search.best_estimator_.max_depth == search.best_params_["max_depth"]


def test_results():
    """As a table, with the scores that sklearn gives."""
    model = RandomForestClassifier(5, random_state=0)
    search = fit(model, {"max_depth": Int(1, 9)}, cv=3, scoring="neg_log_loss",
                 n_trials=5)
    table = pd.DataFrame(search.cv_results_)
    folds = [f"split{i}_test_score" for i in range(3)]
    assert sorted(table) == sorted([
        "params", "mean_test_score", "std_test_score", "rank_test_score",
        "outcome", *folds])
    assert len(table) == 5
    assert set(table.outcome) == {"completed"}
    for row in table.to_dict("records"):
        expected = cross_val_score(clone(model).set_params(**row["params"]), X,
                                   Y, cv=StratifiedKFold(3),
                                   scoring="neg_log_loss")
        assert [row[name] for name in folds] == list(expected)
        assert row["mean_test_score"] == pytest.approx(expected.mean())
        assert row["std_test_score"] == pytest.approx(expected.std())
    best = table[table.rank_test_score == 1].iloc[0]
    assert best.params == search.best_params_
    assert best.mean_test_score == search.best_score_ == (
        table.mean_test_score.max())


def test_pipeline_with_lightgbm():
    """Nothing that went in changes, and the final fit is as in a trial."""
    model = Pipeline([("scale", EditsInput()),
                      ("model", lightgbm(n_estimators=1100, max_depth=2,
                                         n_jobs=None))])
    before, X_before = repr(model), X.copy()
    with warnings.catch_warnings():
        warnings.simplefilter("error", StepTrainingWarning)
        search = fit(model, {"model__num_leaves": Int(2, 4)}, cv=2, n_trials=2,
                     resources_per_trial={"cpu": 2})
    best = search.best_estimator_
    assert trees(best["model"]) == 1100
    assert best["model"].num_leaves == search.best_params_["model__num_leaves"]
    assert best["model"].n_jobs is None
    assert best["scale"].rows_ == 400
    assert repr(model) == before
    with pytest.raises(NotFittedError):
        check_is_fitted(model["model"])
    assert_array_equal(X, X_before)


class FailsInFold(BaseEstimator):
    """Fails, if told to, when the rows of the third of five folds are missing.

    Keeps the number of rows and CPUs it was given.
    """

    def __init__(self, final=0.0, fail=False, n_jobs=None):
        self.final = final
        self.fail = fail
        self.n_jobs = n_jobs

    def fit(self, X, y=None):
        if self.fail and 200 not in X:
            raise RuntimeError("told to fail")
        self.rows_, self.n_jobs_ = len(X), self.n_jobs

    def score(self, X, y=None):
        return self.final


ROWS = np.arange(400.0).reshape(-1, 1)


def test_one_fold_fails():
    """Its trial has no scores, and the search goes on."""
    space = {"fail": Choice([True, False]), "final": Float(0, 1)}
    with pytest.warns(FitFailedWarning, match="told to fail") as got:
        search = fit(FailsInFold(), space, ROWS, n_trials=8,
                     resources_per_trial={"cpu": 2})
    table = pd.DataFrame(search.cv_results_)
    failing = np.array([p["fail"] for p in table.params])
    assert 0 < failing.sum() < 8
    assert_array_equal(table.outcome == "failed", failing)
    scores = table.drop(columns=["params", "outcome"])
    assert scores.shape == (8, 8)
    assert_array_equal(scores.isna(), np.tile(failing[:, None], 8))
    [warning] = [w for w in got if w.category is FitFailedWarning]
    assert str(warning.message).startswith(f"{failing.sum()} of 8 trials")
    assert warning.filename == __file__
    assert not search.best_params_["fail"]
    # All rows, although a trial trains on 320 of them
    best = search.best_estimator_
    assert (best.rows_, best.n_jobs_, best.n_jobs) == (400, 2, None)
    assert best.final == search.best_params_["final"]
    assert search.best_score_ == pytest.approx(best.final)
    row = table.loc[search.best_index_]
    folds = [row[f"split{i}_test_score"] for i in range(5)]
    assert np.mean(folds) == pytest.approx(search.best_score_)


def test_quiet_by_default(capfd):
    fit(FailsInFold(), {"final": Float(0, 1)}, ROWS, n_trials=2)
    assert "trial_" not in capfd.readouterr().out
    fit(FailsInFold(), {"final": Float(0, 1)}, ROWS, n_trials=2, verbose=1)
    assert "trial_" in capfd.readouterr().out


def test_every_trial_fails():
    with pytest.raises(RuntimeError, match="(?s)3 of 3 failed.*told to fail"):
        fit(FailsInFold(fail=True), {"final": Float(0, 1)}, ROWS, n_trials=3)


def test_unseeded_splitter_gives_all_trials_the_same_folds():
    search = fit(Scripted(), {"final": Choice([0.0])}, ROWS, ROWS[:, 0],
                 cv=ShuffleSplit(n_splits=4), scoring=rows_used)
    scores = np.array([search.cv_results_[f"split{i}_test_score"]
                       for i in range(4)])
    assert (scores == scores[:, :1]).all()
    assert len(set(scores[:, 0])) == 4


def one_side_only(model, X, y):
    assert not set(X[:, 0] // 10) & set(model.X_[:, 0] // 10)
    return 1.0


def test_groups():
    search = fit(Scripted(), {"final": Float(0, 1)}, ROWS, ROWS[:, 0],
                 groups=ROWS[:, 0] // 10, cv=GroupKFold(5), n_trials=2,
                 scoring=one_side_only)
    assert search.best_score_ == 1


def no_target(model, X, y):
    assert y is None
    return model.score(X)


@pytest.mark.parametrize("kind", ["frame", "sparse", "texts", "kernel",
                                  "sparse target", "no target"])
def test_kinds_of_input(kind):
    data, y, model, space, scoring = X, Y, LogisticRegression(), "C", None
    if kind == "frame":
        data = pd.DataFrame(X, columns=list("abc"), index=range(1000, 1400))
    elif kind == "sparse":
        data = scipy.sparse.coo_matrix(X)
    elif kind == "texts":
        data = [f"{'good' if v else 'bad'} {i}" for i, v in enumerate(Y)]
        model = make_pipeline(TfidfVectorizer(), model)
        space = "logisticregression__C"
    elif kind == "kernel":
        data, model = X @ X.T, SVC(kernel="precomputed")
    elif kind == "sparse target":
        y = scipy.sparse.csr_matrix(np.column_stack([Y, X[:, 1] > 0]) * 1)
        model, space = OneVsRestClassifier(model), "estimator__C"
    else:
        y, model, space = None, KMeans(2, n_init=1), "tol"
        scoring = no_target
    search = fit(model, {space: Float(0.1, 1)}, data, y, n_trials=2, cv=3,
                 scoring=scoring)
    assert set(search.cv_results_["outcome"]) == {"completed"}
    assert search.best_score_ > 0.6 or kind == "no target"
    if kind == "frame":
        assert list(search.best_estimator_.feature_names_in_) == list("abc")
    if kind == "kernel":
        assert search.best_estimator_.shape_fit_ == (400, 400)


def test_repeating_a_search():
    first, second = (
        fit(LogisticRegression(), {"C": Float(1e-3, 9, log=True)}, cv=3,
            n_trials=6, n_startup_trials=3, max_concurrent_trials=1)
        for _ in range(2))
    assert first.cv_results_["params"] == second.cv_results_["params"]
    assert first.best_score_ == second.best_score_
