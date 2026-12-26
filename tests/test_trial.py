"""One trial, without Ray."""

import warnings

import numpy as np
import pytest
from sklearn.cluster import KMeans
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import SGDClassifier
from sklearn.metrics import get_scorer
from sklearn.multiclass import OneVsRestClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from toys import SCRIPTED, OwnAdapter, RowEditor, Scripted, rows_of

from rehone import _trials
from rehone.search import _pruning_steps

X = np.random.default_rng(0).normal(size=(50, 3))
Y = (X[:, 0] > 0).astype(int)


def make_task(estimator, scoring=None, cpus=None, y=Y, **options):
    scorer = get_scorer(scoring) if scoring else (
        lambda model, X, y: model.score(X, y))
    options = {"max_iter": 1000, "checkpoints": _pruning_steps(10, 3, 1000),
               "steps": None, "enable_pruning": True, **options}
    return _trials.Task(estimator, X, y, [(np.arange(40), np.arange(40, 50))],
                        scorer, options, {"cpu": 1} if cpus is None else cpus)


def run(task, **config):
    reports = []
    with warnings.catch_warnings():
        warnings.simplefilter("error")  # nothing may escape
        _trials.run_trial(task, config, reports.append)
    return reports


def test_pruning_steps():
    assert _pruning_steps(10, 3, 1000) == [10, 30, 90, 270, 810]
    assert _pruning_steps(10, 3, 270) == [10, 30, 90]
    assert _pruning_steps(10, 3, 10) == _pruning_steps(20, 3, 10) == []


def test_scored_at_pruning_steps_and_full_length():
    task = make_task(Scripted(length=300, early=0.1), steps=SCRIPTED)
    reports = run(task, final=0.7)
    assert [r["step"] for r in reports] == [10, 30, 90, 270, 300]
    assert [r["score"] for r in reports] == [0.1, *[0.7] * 4]
    assert [r["complete"] for r in reports] == [False] * 4 + [True]


def test_pruning_off_scores_once():
    task = make_task(Scripted(length=300), steps=SCRIPTED,
                     enable_pruning=False)
    assert [r["step"] for r in run(task)] == [300]


def test_stage_that_edits_its_input():
    """Every checkpoint is scored on the original rows."""
    def scores(copy):
        model = make_pipeline(StandardScaler(copy=copy), SGDClassifier(
            loss="log_loss", random_state=0))
        task = make_task(model, scoring="neg_log_loss", max_iter=100)
        object.__setattr__(task, "X", X * 9 + 5)
        return [r["score"] for r in run(task)]

    assert len(scores(True)) == 4
    assert scores(False) == scores(True)


@pytest.mark.parametrize("kind", ["list", "array of objects"])
def test_stage_that_edits_rows(kind):
    """Of a list too, whose rows a selection shares with it."""
    task = make_task(make_pipeline(RowEditor(), Scripted(length=300)),
                     steps=SCRIPTED)
    object.__setattr__(task, "X", rows_of(kind, range(50)))
    object.__setattr__(task, "scorer", total_of_rows)
    # 40 to 49, each edited once
    assert [r["score"] for r in run(task)] == [445 + 10] * 5
    assert list(task.X) == [[float(i)] for i in range(50)]


def total_of_rows(model, X, y):
    return sum(row[0] for row in model[:-1].transform(X))


def test_model_without_steps():
    [report] = run(make_task(RandomForestClassifier(5)), max_depth=2)
    assert "step" not in report
    assert report["complete"]
    assert "pruning is disabled" in report["warnings"][0]


def test_score_that_is_not_a_number():
    with pytest.raises(ValueError, match="not a number"):
        run(make_task(Scripted(final=float("nan")), steps=SCRIPTED))


def test_scorer_that_needs_probabilities():
    task = make_task(SGDClassifier(loss="log_loss", random_state=0),
                     scoring="neg_log_loss", max_iter=30)
    reports = run(task)
    assert [r["step"] for r in reports] == [10, 30]
    assert all(r["score"] < 0 for r in reports)


@pytest.mark.parametrize("cpus, expected", [
    ({"cpu": 2}, 2), ({"cpu": 2.5}, 2), ({"cpu": 0.5}, 1), ({"gpu": 1}, 1)])
def test_unset_n_jobs_gets_the_reserved_cpus(cpus, expected):
    model, unset = _trials.configure(
        make_task(RandomForestClassifier(), cpus=cpus), {})
    assert model.n_jobs == expected
    assert unset == ["n_jobs"]


def test_nested_n_jobs():
    pipeline = make_pipeline(StandardScaler(), OneVsRestClassifier(
        RandomForestClassifier(n_jobs=3)))
    model, unset = _trials.configure(make_task(pipeline, cpus={"cpu": 2}), {})
    assert unset == ["onevsrestclassifier__n_jobs"]
    assert model[-1].n_jobs == 2
    assert model[-1].estimator.n_jobs == 3  # the user's own
    assert pipeline[-1].n_jobs is None


def test_model_without_a_target():
    task = make_task(KMeans(2, random_state=0), y=None)
    [report] = run(task, n_init=2)
    assert report["score"] < 0
    model = _trials.cloudpickle.loads(_trials._refit(lambda: task, {}))
    assert len(model.labels_) == 50


def test_refit():
    """All rows, the same length, and `n_jobs` unset again."""
    task = make_task(Scripted(length=60), steps=SCRIPTED, cpus={"cpu": 2})
    model = _trials.cloudpickle.loads(
        _trials._refit(lambda: task, {"final": 0.5}))
    assert (len(model.X_), model.steps_) == (50, 60)
    assert (model.n_jobs_, model.n_jobs, model.length) == (2, None, 60)


def test_refit_of_a_model_without_parameters():
    class Bare:
        def full_length(self, model):
            return 5

        def fit_to(self, *args):
            return self

    task = make_task(Scripted(), steps=Bare())
    assert type(_trials.cloudpickle.loads(
        _trials._refit(lambda: task, {}))).__name__ == "Bare"


def test_refit_with_an_adapter_that_returns_another_model(regression):
    task = make_task(Scripted(), steps=OwnAdapter(length=5), y=Y * 1.0)
    model = _trials.cloudpickle.loads(_trials._refit(lambda: task, {}))
    assert len(model.trees_) == 5
