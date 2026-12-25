"""Searches that start from earlier sessions, on Ray."""

import warnings
from collections import Counter

import mlflow
import numpy as np
import optuna
import pytest
from mlflow.tracking import MlflowClient
from optuna.distributions import CategoricalDistribution as Choice
from optuna.distributions import FloatDistribution as Float
from sklearn.linear_model import SGDRegressor
from sklearn.neural_network import MLPRegressor
from test_recording import children, trials_file
from test_sessions import TrialRecord, record
from toys import SCRIPTED, Scripted

from rehone import HoldoutSearch, RayConfig, StepTrainingWarning

X, Y = np.zeros((50, 2)), np.zeros(50)
SPACE = {"final": Float(0, 1)}
TOYS = {"rehone.model_type": "toys.Scripted"}

pytestmark = pytest.mark.usefixtures("ray_cluster", "store")


def fit(mode="fresh", parents=(), space=SPACE, model=None, **options):
    options = {"random_state": 0, "ray_config": RayConfig(storage_path="ray"),
               "steps": SCRIPTED, **options}
    return HoldoutSearch(model or Scripted(length=60), space, mode=mode,
                         parents=parents, **options).fit(X, Y)


def session(*finals):
    """An earlier session with these configs, the best one first."""
    return record(trials=[
        TrialRecord({"final": final}, [(60, -n)], True, "completed")
        for n, final in enumerate(finals)], **TOYS)


def tried(search):
    return [config["final"] for config in search.cv_results_["params"]]


def origins(search):
    """The parent that each trial names, by config."""
    return [(run.data.params["final"], run.data.tags["rehone.parent"])
            for run in children(search.run_id_)
            if "rehone.parent" in run.data.tags]


def test_warm():
    """Reused first, then random until 10 have ended, then guided."""
    finals = [0.5, 0.4, 0.3, 0.2, 0.1]
    parents = [session(*finals, 0.05)]
    options = {"n_seeds": 5, "n_trials": 14, "max_concurrent_trials": 1}
    search = fit("warm", parents, **options)
    configs = tried(search)
    assert configs[:5] == finals and len(configs) == 14
    assert not set(configs[5:]) & {*finals, 0.05}
    random = tried(fit("warm", parents, n_startup_trials=100, **options))
    assert random[:10] == configs[:10]
    assert random[10] != configs[10]


def test_warm_with_the_seed_of_its_parent():
    """New configs are new, and the search still repeats exactly."""
    options = {"n_trials": 5, "max_concurrent_trials": 1, "random_state": 0,
               "enable_pruning": False}
    fresh = fit(**options)
    options |= {"n_trials": 6, "n_seeds": 2}
    warm = fit("warm", [fresh.run_id_], **options)
    assert len(set(tried(fresh) + tried(warm))) == 5 + 4
    assert tried(fit("warm", [fresh.run_id_], **options)) == tried(warm)
    other = fit("warm", [fresh.run_id_], **{**options, "random_state": 1})
    assert set(tried(other)) & set(tried(warm)) == set(tried(warm)[:2])
    both = fit("warm", [fresh.run_id_, warm.run_id_], **options)
    assert len(set(tried(fresh) + tried(warm) + tried(both))) == 5 + 4 + 4


def test_warm_with_four_trials_at_once():
    finals = [0.5, 0.4, 0.3, 0.2, 0.1]
    parent = session(*finals)
    search = fit("warm", [parent], n_trials=20)
    assert len(tried(search)) == 20
    assert Counter(tried(search)) & Counter(finals) == Counter(finals)
    assert sorted(origins(search)) == [(str(f), parent) for f in finals[::-1]]


@pytest.mark.parametrize("at_once, n_trials", [(1, 2), (4, 20)])
def test_greedy(at_once, n_trials):
    """`n_trials` is ignored, and nothing is pruned."""
    a, b, unused = session(0.2, 0.9, 0.3), session(0.4), session(0.2)
    with warnings.catch_warnings():
        warnings.simplefilter("error", UserWarning)
        warnings.simplefilter("ignore", StepTrainingWarning)
        search = fit("greedy", [a, b, unused], n_seeds=3, n_trials=n_trials,
                     max_concurrent_trials=at_once)
    assert sorted(tried(search)) == [0.2, 0.4, 0.9]
    assert set(search.cv_results_["outcome"]) == {"completed"}
    assert search.best_params_ == {"final": 0.9}
    assert len(search.best_estimator_.X_) == 50
    assert search.enable_pruning is None and search.n_trials == n_trials

    run = mlflow.get_run(search.run_id_)
    assert run.data.tags["rehone.mode"] == "greedy"
    assert run.data.tags["rehone.parents"] == f"{a},{b},{unused}"
    assert run.data.params["n_trials"] == "3"
    assert run.data.params["enable_pruning"] == "False"
    assert sorted(origins(search)) == [("0.2", a), ("0.4", b), ("0.9", a)]


@pytest.mark.parametrize("mode, enable_pruning", [
    ("greedy", None), ("greedy", True), ("warm", None), ("warm", False)])
def test_pruning(mode, enable_pruning):
    parent = session(0.9, 0.1, 0.2)
    search = fit(mode, [parent], n_seeds=3, n_trials=3,
                 enable_pruning=enable_pruning, max_concurrent_trials=1)
    assert tried(search) == [0.9, 0.1, 0.2]
    outcomes = list(search.cv_results_["outcome"])
    pruned = mode == "warm" if enable_pruning is None else enable_pruning
    assert outcomes == ["completed"] + ["pruned" if pruned else "completed"] * 2
    params = mlflow.get_run(search.run_id_).data.params
    assert params["enable_pruning"] == str(pruned)


@pytest.mark.parametrize("enable_pruning, passes", [(None, 7), (True, 12)])
def test_greedy_with_partial_fit(enable_pruning, passes):
    """Its own `fit` without pruning, and `max_iter` passes with it."""
    parent = record(trials=[TrialRecord({"alpha": 0.1}, [(12, 1)], True,
                                        "completed")],
                    **{"rehone.model_type":
                       "sklearn.linear_model._stochastic_gradient.SGDRegressor"})
    search = fit("greedy", [parent], {"alpha": Float(0.01, 1)},
                 SGDRegressor(max_iter=7, tol=None), steps=None, n_seeds=1,
                 max_iter=12, enable_pruning=enable_pruning)
    assert search.best_estimator_.t_ == 1 + passes * len(X)


@pytest.mark.parametrize("mode, trials", [("warm", 8), ("greedy", 2)])
def test_fewer_configs_than_asked_for(mode, trials):
    with pytest.warns(UserWarning, match="2 of 5") as got:
        search = fit(mode, [session(0.5, 0.4)], n_trials=8)
    [warning] = [w for w in got if "of 5" in str(w.message)]
    assert warning.filename == __file__
    assert len(tried(search)) == trials
    assert len(origins(search)) == 2


def test_another_model_type():
    with pytest.warns(UserWarning, match="other.Model.*toys.Scripted") as got:
        fit("greedy", [record(**{"rehone.model_type": "other.Model"},
                              trials=[TrialRecord({"final": 0.5}, [(60, 1)],
                                                  True, "completed")])],
            n_seeds=1)
    assert len([w for w in got if "other.Model" in str(w.message)]) == 1


def test_tuples_reach_the_model():
    sizes = {"hidden_layer_sizes": Choice([(5,), (5, 3)])}
    kind = "sklearn.neural_network._multilayer_perceptron.MLPRegressor"
    parent = record(trials=[TrialRecord({"hidden_layer_sizes": (5, 3)},
                                        [(9, 1)], True, "completed")],
                    **{"rehone.model_type": kind})
    model = MLPRegressor(max_iter=5)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        search = fit("greedy", [parent], sizes, model, steps=None, n_seeds=1)
    assert search.best_params_ == {"hidden_layer_sizes": (5, 3)}
    assert search.best_estimator_.hidden_layer_sizes == (5, 3)
    assert len(search.best_estimator_.coefs_) == 3


def test_fresh_search_is_as_before():
    """The configs of Optuna's own sampler with that seed."""
    search = fit(n_trials=4, max_concurrent_trials=1, random_state=7)
    study = optuna.create_study(sampler=optuna.samplers.TPESampler(seed=7))
    assert tried(search) == [
        study.ask(SPACE).params["final"] for _ in range(4)]
    run = mlflow.get_run(search.run_id_)
    assert run.data.tags["rehone.mode"] == "fresh"
    assert run.data.params["n_trials"] == "4"
    assert run.data.params["enable_pruning"] == "True"
    assert "rehone.parents" not in run.data.tags
    assert origins(search) == []


def test_reused_config_proposed_again():
    """Guided search repeats configs in so small a space."""
    a, b = session(0.5), session(0.25, 0.5)
    search = fit("warm", [a, b], {"final": Choice([0.25, 0.5])}, n_seeds=2,
                 n_trials=10, n_startup_trials=2)
    assert len(tried(search)) == 10
    assert sorted(origins(search)) == [("0.25", b), ("0.5", a)]


def test_chain_of_sessions():
    fresh = fit(n_trials=4, enable_pruning=False)
    best = fresh.best_params_["final"]
    warm = fit("warm", [fresh.run_id_], n_seeds=2, n_trials=4,
               enable_pruning=False)
    assert best in tried(warm)
    greedy = fit("greedy", [warm.run_id_, fresh.run_id_], n_seeds=2)
    top = sorted(tried(warm))[-2:]
    assert max(top) in tried(greedy)
    last = fit("greedy", [greedy.run_id_], n_seeds=2)
    assert sorted(tried(last)) == sorted(tried(greedy))
    assert {parent for _, parent in origins(last)} == {greedy.run_id_}
    assert trials_file(last.run_id_)["format"] == 1
    # Every trial, and no session, is a child run
    assert len(MlflowClient().search_runs(["0"])) == 4 + 4 + 4 + 2 + 2
