"""One cross-validated trial and the final fit, without Ray."""

import warnings

import numpy as np
import pandas as pd
import pytest
import scipy.sparse
from sklearn.base import BaseEstimator, TransformerMixin, clone, is_classifier
from sklearn.cluster import KMeans
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression, Ridge, SGDClassifier
from sklearn.metrics import check_scoring
from sklearn.model_selection import ShuffleSplit, cross_val_score
from sklearn.multiclass import OneVsRestClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from test_boosters import lightgbm, trees, xgboost
from toys import CountingScaler, RowEditor, Scripted, rows_of

from rehone import _trials
from rehone._steps import last_stage
from rehone.search import _check_plain_fit, _folds

RNG = np.random.default_rng(0)
X = RNG.normal(size=(100, 3))
Y = (X[:, 0] + RNG.normal(size=100) > 0).astype(int)
LABELS = np.column_stack([Y, X[:, 1] > 0]).astype(int)
ROWS = np.arange(50.0).reshape(-1, 1)


def make_task(estimator, X=X, y=Y, cv=5, scoring=None, cpus=1):
    folds = _folds(cv, X, y, None, is_classifier(estimator))
    return _trials.Task(estimator, X, y, folds, check_scoring(estimator, scoring),
                        None, {"cpu": cpus})


def run(task, **config):
    """The only report of a trial."""
    reports = []
    with warnings.catch_warnings():
        warnings.simplefilter("error", UserWarning)
        _trials.run_trial(task, config, reports.append)
    [report] = reports
    assert report["complete"] and "step" not in report
    assert report["warnings"] == []
    assert report["score"] == pytest.approx(np.mean(report["fold_scores"]))
    return report


def refit(task, **config):
    return _trials.cloudpickle.loads(_trials._refit(lambda: task, config))


KERNEL = X @ X.T
CASES = {
    "array": (LogisticRegression(), X, Y, None),
    "scorer": (LogisticRegression(), X, Y, "neg_log_loss"),
    "regressor": (Ridge(), X, X[:, 1] + X[:, 0] ** 2, "neg_mean_absolute_error"),
    "random model": (RandomForestClassifier(5, random_state=0, n_jobs=1), X, Y,
                     None),
    # Learns on from its last `fit`, unless every fold gets a new copy
    "warm start": (SGDClassifier(warm_start=True, max_iter=5, tol=None,
                                 random_state=0), X, Y, None),
    "frame": (LogisticRegression(),
              pd.DataFrame(X, columns=list("abc"), index=range(1000, 1100)),
              pd.Series(Y, index=range(1000, 1100)), None),
    "sparse": (LogisticRegression(), scipy.sparse.csr_matrix(X), Y, None),
    "texts": (make_pipeline(TfidfVectorizer(), LogisticRegression()),
              [f"{'good' if v > 0 else 'bad'} {i % 7}"
               for i, v in enumerate(X[:, 0])], Y, None),
    "multilabel": (OneVsRestClassifier(LogisticRegression()), X, LABELS, None),
    "kernel": (SVC(kernel="precomputed"), KERNEL, Y, None),
    "no target": (KMeans(2, n_init=2, random_state=0), X, None, None),
}


@pytest.mark.parametrize("cv", [5, ShuffleSplit(n_splits=1, random_state=0)])
@pytest.mark.parametrize("case", CASES)
def test_same_scores_as_sklearn(case, cv):
    model, X, y, scoring = CASES[case]
    task = make_task(model, X, y, cv, scoring)
    expected = cross_val_score(model, X, y, cv=cv, scoring=scoring)
    # KMeans adds up in threads, so its last digit varies
    digits = 1e-12 if case == "no target" else 0
    assert run(task)["fold_scores"] == pytest.approx(
        list(expected), rel=digits, abs=0)
    assert len(set(expected)) > 1 or len(expected) == 1


@pytest.mark.parametrize("case", ["sparse target", "scorer without a target"])
def test_what_cross_val_score_refuses(case):
    """Compared with fitting and scoring each fold by hand."""
    if case == "sparse target":
        model = OneVsRestClassifier(LogisticRegression())
        y, scoring = scipy.sparse.csr_matrix(LABELS), None
    else:
        model, y, scoring = KMeans(2, n_init=2, random_state=0), None, no_target
    task = make_task(model, y=y, scoring=scoring)
    expected = []
    for training, validation in task.splits:
        train, held_out = (None if y is None else y[rows]
                           for rows in (training, validation))
        fitted = clone(model).fit(X[training], train)
        expected.append(no_target(fitted, X[validation], held_out) if scoring
                        else fitted.score(X[validation], held_out))
    assert run(task)["fold_scores"] == pytest.approx(expected, rel=1e-12)
    assert refit(task).predict(X).shape[0] == 100


def no_target(model, X, y):
    assert y is None
    return -float(np.min(model.transform(X), axis=1).sum())


def test_kinds_of_input_reach_the_model():
    frame = CASES["frame"][1]
    task = make_task(LogisticRegression(), frame)
    run(task)
    assert list(refit(task).feature_names_in_) == list("abc")


def test_kernel_is_refitted_on_all_rows():
    task = make_task(SVC(kernel="precomputed"), KERNEL)
    assert refit(task, C=2.0).shape_fit_ == (100, 100)


class EditsInput(TransformerMixin, BaseEstimator):
    def fit(self, X, y=None):
        X *= 2
        return self

    def transform(self, X):
        X *= 2
        return X


@pytest.mark.parametrize("kind", [np.array, pd.DataFrame,
                                  scipy.sparse.csr_matrix])
def test_stage_that_edits_its_input(kind):
    """Every fold gets the original rows, and the caller's stay as they are."""
    data = kind(X)
    task = make_task(make_pipeline(EditsInput(), Recorder()), data, cv=5)
    seen = _trials._score_folds(task, task.estimator)
    # Each value is doubled by `fit`, and again by `transform`; the rows a fold
    # is scored on only by the latter
    assert seen == [pytest.approx(4 * X[a].sum() + 1000 * 2 * X[b].sum())
                    for a, b in task.splits]
    refitted = refit(task)
    assert refitted[-1].sum_ == pytest.approx(4 * X.sum())
    after = data.toarray() if scipy.sparse.issparse(data) else np.asarray(data)
    assert np.array_equal(after, X)


@pytest.mark.parametrize("kind", ["list", "array of objects"])
def test_stage_that_edits_rows(kind):
    """Of a list too, whose rows a selection shares with it."""
    data = rows_of(kind, range(100))
    task = make_task(make_pipeline(RowEditor(), RowRecorder()), data, cv=5)
    seen = _trials._score_folds(task, task.estimator)
    # Edited by `fit` and `transform`; the rows it is scored on only by the latter
    assert seen == [sum(a) + 2 * len(a) + 1000 * (sum(b) + len(b))
                    for a, b in task.splits]
    assert refit(task)[-1].sum_ == sum(range(100)) + 200
    assert list(data) == [[float(i)] for i in range(100)]


class RowRecorder(BaseEstimator):
    """`Recorder` for rows that are lists."""

    def fit(self, X, y=None):
        self.sum_ = sum(row[0] for row in X)

    def score(self, X, y=None):
        return self.sum_ + 1000 * sum(row[0] for row in X)


class Recorder(BaseEstimator):
    """Its score tells which values it was trained and scored on."""

    def fit(self, X, y=None):
        self.sum_ = total(X)

    def score(self, X, y=None):
        return self.sum_ + 1000 * total(X)


def total(X):
    return float(np.asarray(X.sum()).sum())


def test_scaler_is_fitted_on_every_fold():
    CountingScaler.log.clear()
    run(make_task(make_pipeline(CountingScaler(), LogisticRegression())))
    assert CountingScaler.log == [80] * 5


@pytest.mark.parametrize("make, kind", [
    (lightgbm, "LGBMClassifier"), (xgboost, "XGBClassifier")])
def test_more_than_1000_trees(make, kind):
    counts = []

    def count(model, X, y):
        counts.append(trees(model))
        return 1.0

    task = make_task(make(kind, n_estimators=1200, max_depth=2), cv=2,
                     scoring=count)
    run(task)
    assert counts == [1200, 1200]
    assert trees(refit(task)) == 1200


def test_own_early_stopping_is_kept():
    model = SGDClassifier(early_stopping=True, max_iter=500, random_state=0,
                          n_iter_no_change=3)
    _check_plain_fit(model, Y)
    task = make_task(model)
    expected = cross_val_score(model, X, Y, cv=5)
    assert run(task)["fold_scores"] == list(expected)
    assert refit(task).n_iter_ < 500


@pytest.mark.parametrize("pipeline", [False, True])
@pytest.mark.parametrize("make, params", [
    (xgboost, {"early_stopping_rounds": 5}),
    (lightgbm, {"early_stopping_round": 5}),
    (lightgbm, {"n_iter_no_change": 5}),
])
def test_early_stopping_that_needs_validation_rows(make, params, pipeline):
    model = make(**params)
    if pipeline:
        model = make_pipeline(StandardScaler(), model)
    [name] = params
    with pytest.raises(ValueError, match=f"{name}=5.*no validation rows"):
        _check_plain_fit(last_stage(model), Y)


@pytest.mark.parametrize("make", [lightgbm, xgboost])
def test_boosted_models_without_early_stopping(make):
    _check_plain_fit(make(), Y)


class FailsWithout20(BaseEstimator):
    """Fails in the fold that holds out row 20."""

    def __init__(self, fail=True):
        self.fail = fail

    def fit(self, X, y=None):
        if self.fail and 20 not in X:
            raise RuntimeError("told to fail")

    def score(self, X, y=None):
        return float("nan") if 20 in X else 1.0


@pytest.mark.parametrize("fail, message", [
    (True, "told to fail"), (False, "fold 2 is not a number")])
def test_one_fold_fails(fail, message):
    reports = []
    task = make_task(FailsWithout20(), ROWS, None)
    with pytest.raises((RuntimeError, ValueError), match=message):
        _trials.run_trial(task, {"fail": fail}, reports.append)
    assert reports == []


def test_refit_of_a_model_whose_fit_returns_nothing():
    fitted = refit(make_task(Recorder(), ROWS, None))
    assert fitted.sum_ == ROWS.sum()


def test_n_jobs():
    """The reserved CPUs, in every fold and the final fit; then unset again."""
    used = []

    def record(model, X, y):
        used.append(model.n_jobs_)
        return 1.0

    task = make_task(Scripted(), scoring=record, cpus=2)
    run(task)
    assert used == [2] * 5
    model = refit(task, final=0.5)
    assert (len(model.X_), model.n_jobs_, model.n_jobs) == (100, 2, None)
    assert model.final == 0.5
