"""Comparing the best model of a search with an incumbent."""

import dataclasses
import json
import pickle
import subprocess
import sys
import time
from pathlib import Path

import mlflow
import numpy as np
import pytest
import scipy.sparse
from mlflow.tracking import MlflowClient
from numpy.testing import assert_array_equal
from optuna.distributions import CategoricalDistribution as Choice
from optuna.distributions import FloatDistribution as Float
from optuna.distributions import IntDistribution as Int
from sklearn.base import BaseEstimator, clone
from sklearn.cluster import KMeans
from sklearn.ensemble import RandomForestClassifier
from sklearn.exceptions import NotFittedError
from sklearn.linear_model import LogisticRegression, Ridge, SGDRegressor
from sklearn.metrics import roc_auc_score
from sklearn.neural_network import MLPRegressor
from sklearn.pipeline import make_pipeline
from test_boosters import lightgbm
from test_modes import fit as fit_mode
from test_modes import session
from test_search import EditsInput
from test_sessions import PasswordIn, TrialRecord, record
from test_trials import wait_for
from toys import SCRIPTED, Scripted

from rehone import CVSearch, HoldoutSearch, RayConfig, _locations
from rehone._recording import model_type

X, Y = np.zeros((50, 2)), np.zeros(50)
SPACE = {"final": Float(0, 1)}

pytestmark = [pytest.mark.usefixtures("store"),
              pytest.mark.filterwarnings("ignore")]


def fit(kind=HoldoutSearch, model=None, space=SPACE, X=X, y=Y, **options):
    options = {"n_trials": 2, "random_state": 0,
               "ray_config": RayConfig(storage_path="ray"), **options}
    if model is None and kind is HoldoutSearch:
        options["steps"] = SCRIPTED
    model = Scripted() if model is None else model
    return kind(model, space, **options).fit(X, y)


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


@pytest.fixture
def trained(ray_cluster, monkeypatch):
    """The configs trained by `challenger`. Ray needs a connection first."""
    from rehone import _trials

    configs, refit = [], _trials.refit

    def counted(fetch, config, resources):
        configs.append(config)
        assert resources == {"cpu": 1}
        return refit(fetch, config, resources)

    monkeypatch.setattr(_trials, "refit", counted)
    return configs


def earlier(model, *configs, **options):
    """A session of this model with these configs, the best one first."""
    return record(trials=[
        TrialRecord(config, [(None, -n)], True, "completed")
        for n, config in enumerate(configs)],
        **{"rehone.model_type": model_type(model)}, **options)


def beaten(kind=HoldoutSearch, **options):
    """A search that has found a better config, 0.9, than the best one of its
    parent, 0.5."""
    parent = session(0.5, 0.9)
    options = {"mode": "greedy", "parents": [parent], "n_seeds": 2, **options}
    search = fit(kind, Scripted(length=60), **options,
                 **({"steps": SCRIPTED} if kind is HoldoutSearch else {}))
    assert search.best_params_ == {"final": 0.9}
    return search, options["parents"][0]


def content(run_id):
    run = mlflow.get_run(run_id)
    return run.info.status, run.data.to_dictionary()


# With a model

def test_production_model(trained):
    """Scored as it is. Nothing else changes."""
    search = fit(space={"final": Float(0.85, 0.85)})
    trained.clear()
    old = Scripted(0.80).fit(np.ones((9, 2)), np.ones(9))
    before = pickle.dumps(old), pickle.dumps(search)
    X_test, y_test = np.ones((7, 2)), np.ones(7)
    result = search.challenger(X_test, y_test, incumbent=old)
    assert (pickle.dumps(old), pickle.dumps(search)) == before
    assert result.estimator is search.best_estimator_
    assert result.incumbent is old
    assert result.config == {"final": 0.85}
    assert (result.score, result.incumbent_score) == (0.85, 0.80)
    assert result.gain == pytest.approx(0.05)
    assert result.is_better is True
    assert result.parent_run_id is None
    assert [f.name for f in dataclasses.fields(result)] == [
        "estimator", "config", "score", "incumbent", "incumbent_score",
        "gain", "is_better", "parent_run_id"]
    with pytest.raises(dataclasses.FrozenInstanceError):
        result.gain = 1
    assert trained == []


def test_margin(trained):
    """The gain must be larger than it."""
    search = fit(space={"final": Float(-41.8, -41.8)})
    result = search.challenger(X, Y, Scripted(-42.0).fit(X, Y), min_gain=0.5)
    assert result.gain == pytest.approx(0.2) and result.is_better is False
    search = fit(space={"final": Float(0.75, 0.75)})
    old = Scripted(0.5).fit(X, Y)
    for margin, better in ((0, True), (0.2, True), (0.25, False),
                           (np.float32(0.25), False), (1, False)):
        assert search.challenger(X, Y, old, margin).is_better is better
    for final in (0.75, 0.8):
        result = search.challenger(X, Y, Scripted(final).fit(X, Y))
        assert result.is_better is False
        assert result.gain == 0.75 - final


def data(n_rows, seed):
    X = np.random.default_rng(seed).normal(size=(n_rows, 3))
    return X, (X[:, 0] + X[:, 1] > 0).astype(int)


@pytest.mark.parametrize("form", ["array", "coo"])
def test_another_kind_of_model(trained, form):
    X, y = data(200, 0)
    X_test, y_test = data(50, 1)
    old = LogisticRegression().fit(X[:, ::-1], y)
    search = fit(model=lightgbm(n_estimators=5),
                 space={"num_leaves": Int(3, 5)}, X=X, y=y, scoring="roc_auc")
    given = scipy.sparse.coo_matrix(X_test) if form == "coo" else X_test
    trained.clear()
    result = search.challenger(given, y_test, old)
    for model, score in ((result.estimator, result.score),
                         (old, result.incumbent_score)):
        assert score == roc_auc_score(
            y_test, model.predict_proba(X_test)[:, 1])
    assert result.score != result.incumbent_score
    assert trained == []


def test_stage_that_edits_its_input(ray_cluster):
    X, y = data(100, 0)
    X_test, y_test = data(50, 1)
    model = make_pipeline(EditsInput(), LogisticRegression())
    search = fit(model=model, X=X, y=y, space={
        "logisticregression__C": Float(0.1, 1)})
    old = clone(model).fit(X[:20].copy(), y[:20])
    expected = [m.score(X_test.copy(), y_test)
                for m in (search.best_estimator_, old)]
    before = X_test.copy()
    result = search.challenger(X_test, y_test, old)
    assert [result.score, result.incumbent_score] == expected
    assert_array_equal(X_test, before)


class EditsRows(BaseEstimator):
    """Scores what the first row and target hold, after changing them."""

    def __init__(self, first=0.0):
        self.first = first

    def fit(self, X, y=None):
        self.fitted_ = True
        return self

    def score(self, X, y=None):
        X[0][0] += 1
        y[0] += 1
        return self.first + X[0][0] + y[0]


@pytest.mark.parametrize("kind", ["list", "array of objects"])
def test_rows_that_are_edited(ray_cluster, kind):
    search = fit(model=EditsRows(), space={"first": Float(0, 0)},
                 X=[[0.0]] * 10, y=[0.0] * 10)
    X_test, y_test = [[0.0], [0.0]], [0.0, 0.0]
    if kind != "list":
        X_test = np.empty(2, dtype=object)
        X_test[:] = [[0.0], [0.0]]
    result = search.challenger(X_test, y_test, EditsRows().fit(X))
    assert (result.score, result.incumbent_score) == (2, 2)
    assert list(X_test) == [[0.0], [0.0]] and y_test == [0.0, 0.0]


def test_no_target(ray_cluster):
    X, _ = data(100, 0)
    search = fit(model=KMeans(random_state=0), y=None, X=X,
                 space={"n_clusters": Int(4, 5)})
    old = KMeans(2, random_state=0).fit(X)
    result = search.challenger(X, None, old)
    assert result.incumbent_score == pytest.approx(old.score(X))
    assert result.is_better


RESTORED = """
import pickle, sys
import numpy as np
with open("search.pkl", "rb") as file:
    search, old = pickle.load(file)
result = search.challenger(np.zeros((9, 2)), np.zeros(9), old)
print("GAIN", result.gain, "ray" in sys.modules)
"""


def test_restored_search_with_a_model(ray_cluster, tmp_path):
    search = fit(space={"final": Float(0.75, 0.75)})
    (tmp_path / "search.pkl").write_bytes(
        pickle.dumps((search, Scripted(0.5).fit(X, Y))))
    done = subprocess.run([sys.executable, "-c", RESTORED], text=True,
                          capture_output=True)
    assert "GAIN 0.25 False" in done.stdout, done.stderr
    _, run = content(search.run_id_)
    assert run["metrics"]["challenger_gain"] == 0.25


# With the best config of the first parent

@pytest.mark.parametrize("kind, options", [
    (HoldoutSearch, {}), (HoldoutSearch, {"enable_pruning": True}),
    (CVSearch, {"cv": 2})])
def test_first_parent(trained, kind, options):
    first, second = session(0.5, 0.9), session(0.7, 0.95)
    search, _ = beaten(kind, parents=[first, second], n_seeds=3, **options)
    trained.clear()
    result = search.challenger(X[:9], Y[:9])
    assert trained == [{"final": 0.5}]
    assert result.parent_run_id == first
    assert result.estimator is search.best_estimator_
    assert (result.score, result.incumbent_score) == (0.9, 0.5)
    assert result.gain == 0.4 and result.is_better
    # Trained like the best one: on all rows, to the same length
    for model in (result.estimator, result.incumbent):
        assert (len(model.X_), model.steps_) == (50, 60)
        assert model.n_jobs is None and model.n_jobs_ == 1
    # On other test rows, without training again
    again = search.challenger(X, Y, result.incumbent)
    assert again.gain == 0.4 and len(trained) == 1


@pytest.mark.parametrize("kind, options", [
    (HoldoutSearch, {"enable_pruning": True, "max_iter": 12}),
    (HoldoutSearch, {"enable_pruning": False}), (CVSearch, {"cv": 3})])
def test_same_model_as_a_search_gives(trained, kind, options):
    """Its predictions are those of a search whose best config it is."""
    X, _ = data(200, 0)
    y = X @ [1.0, 2.0, 3.0]
    model = SGDRegressor(random_state=0, max_iter=7, tol=None)
    parent = earlier(model, {"alpha": 5.0}, {"alpha": 0.001})
    search = fit(kind, model, {"alpha": Float(1e-4, 9)}, X, y, mode="greedy",
                 parents=[parent], n_seeds=2, **options)
    assert search.best_params_ == {"alpha": 0.001}
    result = search.challenger(X, y)
    expected = fit(kind, model, {"alpha": Choice([5.0])}, X, y, n_trials=1,
                   **options).best_estimator_
    assert_array_equal(result.incumbent.predict(X), expected.predict(X))
    assert result.incumbent.t_ == expected.t_ == search.best_estimator_.t_


def test_resources_of_a_trial(ray_cluster, monkeypatch):
    """Reserved for the incumbent too, and not waited for if they are gone."""
    from rehone import _trials

    search, _ = beaten(resources_per_trial={"cpu": 2})
    reserved, refit = [], _trials.refit
    monkeypatch.setattr(_trials, "refit", lambda fetch, config, resources: (
        reserved.append(resources) or refit(fetch, config, resources)))
    assert search.challenger(X, Y).incumbent.n_jobs_ == 2
    assert reserved == [{"cpu": 2}]
    search._task = dataclasses.replace(search._task, resources={"cpu": 99})
    with pytest.raises(ValueError, match="No machine"):
        search.challenger(X, Y)
    assert len(reserved) == 1


def test_parent_without_completed_trials(trained):
    empty, first = record(trials=()), session(0.5, 0.9)
    search, _ = beaten(parents=[empty, first])
    assert search.challenger(X, Y).parent_run_id == first


def test_tied_scores(trained):
    """The parent's `best_params_`, though another trial ended first."""
    parent = record(
        trials=[TrialRecord({"final": f}, [(60, 1)], True, "completed")
                for f in (0.3, 0.5, 0.9)],
        **{"rehone.model_type": "toys.Scripted"})
    MlflowClient().log_param(parent, "best_params", json.dumps({"final": 0.5}))
    search, _ = beaten(parents=[parent], n_seeds=3)
    assert search.challenger(X, Y).incumbent.final == 0.5


def test_best_params_of_a_real_parent(trained):
    """It says which trial was the best one, in a search with ties."""
    space = {"length": Int(30, 90)}
    parent = fit(model=Scripted(0.5), space=space, steps=SCRIPTED, n_trials=8,
                 enable_pruning=False)
    search = fit(model=Scripted(0.5), space=space, steps=SCRIPTED, n_seeds=8,
                 mode="greedy", parents=[parent.run_id_])
    result = search.challenger(X, Y)
    assert result.incumbent.length == parent.best_params_["length"]


def test_interrupted_parent(trained):
    parent = record(
        trials=[TrialRecord({"final": f}, [(60, score)], True, "completed")
                for f, score in ((0.3, 1), (0.5, 3), (0.9, 2))],
        error=KeyboardInterrupt(), **{"rehone.model_type": "toys.Scripted"})
    search, _ = beaten(parents=[parent], n_seeds=3)
    assert search.challenger(X, Y).incumbent.final == 0.5


def test_whole_number_and_fraction(trained):
    """One feature, or all of them."""
    X, y = data(200, 0)
    model = RandomForestClassifier(5, random_state=0)
    search = fit(model=model, space={"max_features": Float(0.1, 1.0)}, X=X,
                 y=y, mode="greedy", n_seeds=1,
                 parents=[earlier(model, {"max_features": 1})])
    assert type(search.best_params_["max_features"]) is float
    trained.clear()
    result = search.challenger(X, y)
    assert len(trained) == 1
    assert type(result.incumbent.max_features) is int
    assert result.incumbent.estimators_[0].max_features_ == 1
    assert result.estimator.estimators_[0].max_features_ == 3


def test_config_outside_the_space(trained):
    search, parent = beaten(space={"final": Float(0.6, 1)}, n_seeds=1)
    result = search.challenger(X, Y)
    assert result.incumbent.final == 0.5 and result.parent_run_id == parent


class LastToReport(Scripted):
    """With 0.1, waits until another trial is past its first checkpoint."""

    def __init__(self, final=0.0, length=60, folder="."):
        super().__init__(final, length=length)
        self.folder = folder

    def fit(self, X, y, previous=None):
        sign = Path(self.folder, "past the first checkpoint")
        if previous is not None:
            sign.touch()
        for _ in range(600):
            if self.final != 0.1 or sign.exists():
                return super().fit(X, y, previous)
            time.sleep(0.1)
        raise AssertionError("no other trial came first")


def test_config_pruned_in_this_search(trained, tmp_path):
    model = LastToReport(folder=str(tmp_path))
    parent = earlier(model, *({"final": f} for f in (0.1, 0.7, 0.8, 0.9)))
    search = fit(model=model, n_seeds=4, steps=SCRIPTED, mode="greedy",
                 parents=[parent], enable_pruning=True)
    outcomes = {config["final"]: outcome for config, outcome in zip(
        search.cv_results_["params"], search.cv_results_["outcome"])}
    assert outcomes[0.1] == "pruned"
    assert search.challenger(X, Y).incumbent.final == 0.1


def test_same_config(trained):
    parent = session(0.9, 0.5)
    search = fit_mode("greedy", [parent], n_seeds=2)
    trained.clear()
    for one in (search, pickle.loads(pickle.dumps(search))):
        result = one.challenger(X, Y)
        assert result.incumbent is one.best_estimator_
        assert (result.gain, result.is_better) == (0, False)
        assert result.score == result.incumbent_score == 0.9
        assert result.parent_run_id == parent
    assert trained == []


def test_added_and_removed_parameters(trained):
    parent = earlier(Scripted(), {"final": 0.5, "length": 60},
                     {"final": 0.9, "length": 30})
    model = Scripted(length=30, early=0.0)
    search = fit(model=model, space={"final": Float(0, 1),
                                     "early": Float(0, 1)},
                 steps=SCRIPTED, mode="greedy", parents=[parent], n_seeds=2)
    result = search.challenger(X, Y)
    assert result.incumbent.get_params() == {
        **model.get_params(), "final": 0.5, "length": 60}
    assert result.incumbent.steps_ == 60


def test_ray_was_shut_down(no_ray):
    search, _ = beaten()
    no_ray.shutdown()
    assert search.challenger(X, Y).incumbent.final == 0.5
    assert no_ray.is_initialized()


# Mistakes

def network(sizes):
    model = MLPRegressor(hidden_layer_sizes=(9,), max_iter=5)
    parent = earlier(model, {"hidden_layer_sizes": (5, 3)},
                     {"hidden_layer_sizes": (5,)})
    X, y = data(60, 0)
    return fit(model=model, space={"hidden_layer_sizes": Choice(sizes)}, X=X,
               y=y, mode="greedy", parents=[parent], n_seeds=1), X, y


def test_tuple_found_nowhere(trained):
    search, X, y = network([(5,)])
    trained.clear()
    with pytest.raises(ValueError, match="'hidden_layer_sizes'.*incumbent"):
        search.challenger(X, y)
    assert trained == []
    search, X, y = network([(5,), (5, 3)])
    assert search.challenger(X, y).incumbent.hidden_layer_sizes == (5, 3)


def test_another_type_of_model(trained):
    parent = record(
        trials=[TrialRecord({"final": f}, [(60, -f)], True, "completed")
                for f in (0.5, 0.9)], **{"rehone.model_type": "other.Model"})
    search, _ = beaten(parents=[parent])
    trained.clear()
    with pytest.raises(ValueError, match="other.Model.*toys.Scripted"):
        search.challenger(X, Y)
    assert trained == []


def test_not_fitted():
    with pytest.raises(NotFittedError):
        HoldoutSearch(Scripted(), SPACE).challenger(X, Y)


@pytest.fixture
def mistake(trained):
    """Checks that a comparison trains nothing and leaves the run as it was."""
    def check(search, message, *args, error=ValueError, **options):
        before = content(search.run_id_)
        trained.clear()
        with pytest.raises(error, match=message) as caught:
            search.challenger(*(args or (X, Y)), **options)
        assert trained == [] and content(search.run_id_) == before
        return str(caught.value)

    return check


def test_mistakes(mistake):
    fresh = fit(n_trials=1)
    mistake(fresh, "no parents.*as incumbent")
    search, parent = beaten()
    for margin in (-0.1, float("nan"), float("inf"), "0.1", None):
        assert repr(margin) in mistake(search, "min_gain", min_gain=margin)
    mistake(search, "inconsistent numbers of samples", X, Y[:9])
    mistake(pickle.loads(pickle.dumps(search)),
            f"training data isn't stored.*{parent}.*as incumbent")


def test_test_data_that_does_not_fit(mistake):
    X, _ = data(50, 0)
    search = fit(model=Ridge(), space={"alpha": Float(0.1, 9e9)}, X=X,
                 y=X[:, 0], mode="greedy", n_seeds=2, parents=[
                     earlier(Ridge(), {"alpha": 1e9}, {"alpha": 0.5})])
    assert search.best_params_ == {"alpha": 0.5}
    mistake(search, "2 features", X[:, :2], X[:, 0])


def no_number(model, X, y):
    """No score for some models, once they are trained on all 50 rows."""
    return float("nan") if len(model.X_) == 50 and model.final in (
        0.3, 0.95) else model.final


def test_score_that_is_not_a_number(mistake, trained):
    good, _ = beaten(scoring=no_number)
    mistake(good, "the incumbent is not a number",
            incumbent=Scripted(0.3).fit(X, Y))
    bad = fit_mode("greedy", [session(0.5, 0.95)], n_seeds=2,
                   scoring=no_number)
    mistake(bad, "best_estimator_ is not a number")
    # The incumbent has to be trained to find out
    search, _ = beaten(parents=[session(0.3, 0.9)], scoring=no_number)
    before = content(search.run_id_)
    with pytest.raises(ValueError, match="the incumbent is not a number"):
        search.challenger(X, Y)
    assert content(search.run_id_) == before


@pytest.mark.parametrize("incumbent", [None, Scripted(0.5).fit(X, Y)])
def test_deleted_run(mistake, store, monkeypatch, incumbent):
    search, _ = beaten()
    monkeypatch.setattr(_locations, "tracking", lambda config: PasswordIn(store))
    MlflowClient().delete_run(search.run_id_)
    message = mistake(search, "was deleted", incumbent=incumbent)
    assert search.run_id_ in message and "http://***@h:5000" in message
    assert "pw-8c1f" not in message
    search.run_id_, run_id = "0" * 32, search.run_id_
    with pytest.raises(ValueError, match="'0{32}'.*does not exist") as error:
        search.challenger(X, Y, incumbent)
    assert "http://***@h:5000" in str(error.value)
    assert "pw-8c1f" not in str(error.value)
    MlflowClient().restore_run(run_id)


# What is recorded

def test_recording(trained):
    search, parent = beaten()
    status, before = content(search.run_id_)
    models = MlflowClient().search_registered_models()
    search.challenger(X, Y, min_gain=0.1)
    new = {"metrics": {"challenger_score": 0.9, "incumbent_score": 0.5,
                       "challenger_gain": 0.4},
           "tags": {"rehone.incumbent": parent, "rehone.min_gain": "0.1",
                    "rehone.is_better": "True"}}
    status, after = content(search.run_id_)
    assert status == "FINISHED"
    assert after == {"metrics": before["metrics"] | new["metrics"],
                     "tags": before["tags"] | new["tags"],
                     "params": before["params"]}

    # A second one replaces all of it, also by lower values
    old = make_pipeline(EditsInput(), Scripted(1.0)).fit(np.ones((9, 2)),
                                                         np.ones(9))
    search.challenger(X.copy(), Y, old)
    status, last = content(search.run_id_)
    assert status == "FINISHED"
    assert last["metrics"]["challenger_gain"] == 0.9 - 1.0
    assert last["metrics"]["incumbent_score"] == 1.0
    assert last["tags"] == after["tags"] | {
        "rehone.incumbent": model_type(old), "rehone.min_gain": "0.0",
        "rehone.is_better": "False"}
    assert "scripted=toys.Scripted" in last["tags"]["rehone.incumbent"]
    assert MlflowClient().search_registered_models() == models == []


def test_clock_that_is_behind(ray_cluster, monkeypatch):
    """As on another machine. The second comparison still counts."""
    from rehone import _recording

    search = fit(space={"final": Float(0.5, 0.5)}, scoring=less_first_value)
    search.challenger(X, Y, Scripted(0.25).fit(X, Y))
    monkeypatch.setattr(_recording, "get_current_time_millis", lambda: 1000)
    search.challenger(X + 1, Y, Scripted(0.75).fit(X, Y))
    _, run = content(search.run_id_)
    assert run["metrics"] == {
        "best_score": 0.5, "challenger_score": -0.5, "incumbent_score": -0.25,
        "challenger_gain": -0.25}


def less_first_value(model, X, y):
    return model.final - X[0, 0]


def test_infinite_scores(ray_cluster):
    search = fit(space={"final": Float(0.5, 0.5)}, scoring=minus_infinity)
    assert search.challenger(X, Y, Scripted().fit(X, Y)).gain == 0


def minus_infinity(model, X, y):
    return float("-inf") if len(model.X_) == 50 else 0.0


def test_recording_that_fails(ray_cluster, monkeypatch):
    search = fit(n_trials=1)

    def fail(*args, **options):
        raise OSError("the server went away")

    monkeypatch.setattr(MlflowClient, "log_batch", fail)
    with pytest.raises(OSError, match="went away"):
        search.challenger(X, Y, Scripted().fit(X, Y))
