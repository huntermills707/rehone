"""Many trials, on Ray."""

import os
import time

import numpy as np
import pytest
from optuna.distributions import CategoricalDistribution as Choice
from optuna.distributions import FloatDistribution as Float
from optuna.trial import TrialState
from sklearn.neural_network import MLPRegressor
from test_trial import make_task
from toys import SCRIPTED, Scripted

from rehone import _trials
from rehone._trials import COMPLETED, FAILED, PRUNED

PRUNING = {"max_t": 1000, "grace_period": 10, "reduction_factor": 3}


@pytest.fixture
def run(ray_cluster, tmp_path):
    def run(task, space, **options):
        options = {"n_trials": 6, "n_startup_trials": 10, "seed": 0,
                   "max_concurrent_trials": 1, "pruning": PRUNING,
                   "storage_path": str(tmp_path), "on_end": None,
                   "name": f"run-{time.time_ns()}", **options}
        with _trials.held(task) as fetch:
            records, messages = _trials.run_trials(
                fetch, space, task.resources, **options)
        assert len(records) == options["n_trials"]
        return records

    return run


def scripted(**params):
    options = {name: params.pop(name) for name in ("max_iter", "checkpoints")
               if name in params}
    return make_task(Scripted(**params), steps=SCRIPTED, **options)


def test_which_trials_are_pruned(run):
    """The same trials as successive halving, one trial at a time."""
    records = run(scripted(length=60), {"final": Float(0, 1)}, n_trials=12)
    seen = {10: [], 30: []}
    for record in records:
        score, steps = record.config["final"], 60
        for step, scores in seen.items():
            poor = len(scores) > 0 and score < np.percentile(scores, 100 * 2 / 3)
            scores.append(score)
            if poor:
                steps = step
                break
        assert record.steps == steps
        assert record.outcome == (COMPLETED if steps == 60 else PRUNED)
        assert record.last_score == score
        assert record.score == (score if steps == 60 else None)
    assert {r.outcome for r in records} == {COMPLETED, PRUNED}


def test_stopped_on_the_last_report_is_completed(run):
    """Ray stops every trial that reaches `max_t`."""
    task = scripted(length=30, max_iter=30, checkpoints=[10])
    records = run(task, {"final": Choice([1.0])}, n_trials=3,
                  pruning={**PRUNING, "max_t": 30})
    assert [r.outcome for r in records] == [COMPLETED] * 3
    assert [r.steps for r in records] == [30] * 3


def test_without_pruning(run):
    records = run(scripted(length=60, checkpoints=[]),
                  {"final": Float(0, 1)}, pruning=None)
    assert {r.outcome for r in records} == {COMPLETED}
    assert {len(r.reports) for r in records} == {1}


@pytest.fixture
def studies(monkeypatch):
    """The Optuna studies that searches made."""
    made = []

    class Watched(_trials.OptunaSearch):
        def _setup_study(self, *args):
            super()._setup_study(*args)
            made.append(self._ot_study)

    monkeypatch.setattr(_trials, "OptunaSearch", Watched)
    return made


def test_failed_trials_do_not_reach_optuna_as_results(run, studies):
    space = {"fail": Choice([True, False]), "final": Float(0, 1)}
    records = run(scripted(), space, n_trials=8)
    failed = [r for r in records if r.config["fail"]]
    assert 0 < len(failed) < 8
    for record in failed:
        assert (record.outcome, record.steps) == (FAILED, None)
        assert "told to fail" in record.error
    states = [t.state for t in studies[0].trials]
    assert states == [TrialState.FAIL if r.config["fail"]
                      else TrialState.COMPLETE for r in records]


def configs(records):
    return [r.config for r in records]


def test_random_start(run):
    task, space = scripted(), {"final": Float(0, 1)}
    all_random = configs(run(task, space, n_trials=5))
    assert configs(run(task, space, n_trials=5)) == all_random  # same seed
    guided = configs(run(task, space, n_trials=5, n_startup_trials=3))
    assert guided[:3] == all_random[:3]
    assert guided[3] != all_random[3]


def test_running_trials_do_not_count_as_random_ones(run):
    """The fifth config is drawn after one trial has ended, not four."""
    space = {"wait": Float(0.1, 1.5)}
    options = {"n_trials": 5, "max_concurrent_trials": 4}
    few = run(scripted(), space, n_startup_trials=4, **options)
    many = run(scripted(), space, n_startup_trials=10, **options)
    assert few[-1].config == many[-1].config


def test_same_score_in_a_reused_process(run):
    X = np.random.default_rng(0).normal(size=(50, 3))
    model = MLPRegressor(hidden_layer_sizes=(5,), random_state=0)
    task = make_task(model, y=X[:, 0], max_iter=30)
    alone = []
    _trials.run_trial(task, {"alpha": 0.1}, alone.append)
    records = run(task, {"alpha": Choice([0.1])}, n_trials=4)
    assert {tuple(r.reports) for r in records} == {
        tuple((r["step"], r["score"]) for r in alone)}


def process(model, X, y):
    return os.getpid()


def test_processes_are_reused(run):
    task = scripted()
    object.__setattr__(task, "scorer", process)
    records = run(task, {"final": Float(0, 1)}, pruning=None)
    assert len({r.score for r in records}) == 1


def test_ray_frees_the_data_after_every_search(ray_cluster, tmp_path):
    def used():
        return (ray_cluster.cluster_resources()["object_store_memory"]
                - ray_cluster.available_resources()["object_store_memory"])

    before = used()
    for _ in range(3):
        task = make_task(Scripted(), steps=SCRIPTED)
        object.__setattr__(task, "X", np.random.rand(1_250_000, 5))  # 50 MB
        with _trials.held(task) as fetch:
            assert fetch().X.shape == (1_250_000, 5)
            wait_for(lambda: used() - before > 40e6)
            _trials.run_trials(
                fetch, {"final": Float(0, 1)}, task.resources, n_trials=2,
                n_startup_trials=10, seed=0, max_concurrent_trials=1,
                pruning=None, storage_path=str(tmp_path), on_end=None,
                name="memory")
        wait_for(lambda: used() - before < 10e6)


def wait_for(condition):
    for _ in range(100):
        if condition():
            return
        time.sleep(0.1)
    raise AssertionError("still not true after 10 seconds")
