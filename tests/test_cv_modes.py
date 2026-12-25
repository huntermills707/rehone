"""What a cross-validated search records, and searches with parents of either
class."""

import warnings
from collections import Counter

import mlflow
import numpy as np
import pytest
from mlflow.tracking import MlflowClient
from optuna.distributions import CategoricalDistribution as Choice
from optuna.distributions import FloatDistribution as Float
from sklearn.base import BaseEstimator
from sklearn.exceptions import FitFailedWarning
from sklearn.model_selection import KFold
from test_recording import children, trials_file
from test_sessions import TrialRecord, record
from toys import SCRIPTED

from rehone import CVSearch, HoldoutSearch, RayConfig, find_sessions

X, Y = np.arange(50.0).reshape(-1, 1), np.zeros(50)
SPACE = {"first": Float(0, 1), "others": Float(0, 1)}
HOLDOUT_ONLY = {"validation", "max_iter", "enable_pruning", "steps",
                "grace_period", "reduction_factor"}

pytestmark = pytest.mark.usefixtures("ray_cluster", "store")


class Uneven(BaseEstimator):
    """Scores `first` on the rows of the first fold, and `others` elsewhere."""

    def __init__(self, first=0.0, others=0.0, fail=False, length=30):
        self.first = first
        self.others = others
        self.fail = fail
        self.length = length

    def fit(self, X, y=None, previous=None):
        if self.fail and 40 not in X:  # in the last fold
            raise RuntimeError("told to fail")
        self.rows_ = len(X)
        return self

    def score(self, X, y=None):
        return self.first if 0 in X else self.others


TYPE = {"rehone.model_type": "test_cv_modes.Uneven"}


def fit(kind=CVSearch, space=SPACE, **options):
    options = {"random_state": 0, "n_trials": 6,
               "ray_config": RayConfig(storage_path="ray"), **options}
    if kind is HoldoutSearch:
        options["steps"] = SCRIPTED
    with warnings.catch_warnings():
        warnings.simplefilter("error", UserWarning)
        return kind(Uneven(), space, **options).fit(X, Y)


def session(kind, *configs):
    """An earlier session with these configs, the best one first."""
    folds = [0.5, 0.25] if kind == "CVSearch" else None
    return record(trials=[
        TrialRecord(dict(zip(SPACE, config)), [(None, -n)], True, "completed",
                    fold_scores=folds) for n, config in enumerate(configs)],
        **TYPE, **{"rehone.session": kind})


def tried(search):
    return [tuple(config[name] for name in SPACE)
            for config in search.cv_results_["params"]]


# Recording

def test_what_is_recorded():
    search = fit(cv=5, data_label="prod")
    run = mlflow.get_run(search.run_id_)
    assert run.info.status == "FINISHED"
    assert run.data.tags["rehone.session"] == "CVSearch"
    assert run.data.tags["rehone.data_label"] == "prod"
    assert run.data.params["cv"] == "5"
    assert run.data.params["n_trials"] == "6"
    assert not HOLDOUT_ONLY & set(run.data.params)
    assert run.data.metrics["best_score"] == search.best_score_

    client, results = MlflowClient(), search.cv_results_
    recorded = {}
    for trial in children(search.run_id_):
        assert trial.data.tags["rehone.outcome"] == "completed"
        assert trial.data.tags["rehone.steps"] == "unknown"
        history = {name: [(m.step, m.value) for m in client.get_metric_history(
            trial.info.run_id, name)] for name in trial.data.metrics}
        recorded[trial.data.params["first"]] = history
    assert len(recorded) == 6
    for i, config in enumerate(results["params"]):
        assert recorded[str(config["first"])] == {
            "score": [(0, results["mean_test_score"][i])],
            "score_std": [(0, results["std_test_score"][i])],
            "fold_score": [(fold, results[f"split{fold}_test_score"][i])
                           for fold in range(5)]}
        assert results["split0_test_score"][i] == config["first"]
        assert results["split4_test_score"][i] == config["others"]

    file = trials_file(search.run_id_)
    holdout = trials_file(fit(HoldoutSearch, n_trials=1).run_id_)
    assert file["format"] == holdout["format"] == 1
    assert file.keys() == holdout.keys()
    assert file["trials"][0].keys() == holdout["trials"][0].keys()
    assert Counter(t["score"] for t in file["trials"]) == Counter(
        results["mean_test_score"])
    assert {t["steps"] for t in file["trials"]} == {None}


def test_splitter_and_failed_trial():
    with pytest.warns(FitFailedWarning, match="told to fail"):
        search = CVSearch(
            Uneven(), {"fail": Choice([False, True])}, cv=KFold(5), n_trials=6,
            random_state=0, ray_config=RayConfig(storage_path="ray")).fit(X, Y)
    assert mlflow.get_run(search.run_id_).data.params["cv"] == repr(KFold(5))
    failed = [run for run in children(search.run_id_)
              if run.data.params["fail"] == "True"]
    assert 0 < len(failed) < 6
    for run in failed:
        assert run.info.status == "FAILED"
        assert "told to fail" in run.data.tags["rehone.error"]
        assert not run.data.metrics


# Modes, with four trials at once unless said otherwise

@pytest.mark.parametrize("parent", ["CVSearch", "HoldoutSearch"])
def test_greedy(parent):
    configs = [(0.5, 0.1), (0.9, 0.2), (0.1, 0.9)]
    run_id = session(parent, *configs, (0.3, 0.3))
    search = fit(mode="greedy", parents=[run_id], n_seeds=3, cv=5)
    assert Counter(tried(search)) == Counter(configs)
    assert set(search.cv_results_["outcome"]) == {"completed"}
    assert not np.isnan(search.cv_results_["split4_test_score"]).any()
    assert search.best_params_ == {"first": 0.1, "others": 0.9}
    assert search.best_score_ == pytest.approx((0.1 + 4 * 0.9) / 5)
    assert search.best_estimator_.rows_ == 50
    run = mlflow.get_run(search.run_id_)
    assert run.data.tags["rehone.mode"] == "greedy"
    assert run.data.tags["rehone.parents"] == run_id
    assert run.data.params["n_trials"] == "3"
    assert not HOLDOUT_ONLY & set(run.data.params)
    assert set(origins_of(search)) == {run_id}


def origins_of(search):
    return [run.data.tags.get("rehone.parent") for run in
            children(search.run_id_)]


@pytest.mark.parametrize("parent", ["CVSearch", "HoldoutSearch"])
def test_warm(parent):
    configs = [(0.5, 0.1), (0.9, 0.2)]
    run_id = session(parent, *configs)
    search = fit(mode="warm", parents=[run_id], n_seeds=2, n_trials=7, cv=3)
    assert len(tried(search)) == 7
    assert Counter(tried(search)) & Counter(configs) == Counter(configs)
    assert Counter(origins_of(search)) == {run_id: 2, None: 5}
    assert set(search.cv_results_["outcome"]) == {"completed"}
    assert not HOLDOUT_ONLY & set(mlflow.get_run(search.run_id_).data.params)


@pytest.mark.parametrize("kind", [CVSearch, HoldoutSearch])
def test_both_kinds_together(kind):
    """The best config of the first parent, then the best of the other."""
    a = session("HoldoutSearch", (0.1, 0.1), (0.2, 0.2))
    b = session("CVSearch", (0.3, 0.3), (0.4, 0.4))
    assert find_sessions() == [b, a]
    greedy = {"mode": "greedy", "n_seeds": 2}
    together = fit(kind, parents=[b, a], **greedy)
    assert Counter(tried(together)) == Counter([(0.3, 0.3), (0.1, 0.1)])
    assert Counter(origins_of(together)) == {a: 1, b: 1}
    for parents, first in ([b, a], (0.3, 0.3)), ([a, b], (0.1, 0.1)):
        ordered = fit(kind, parents=parents, max_concurrent_trials=1, **greedy)
        assert tried(ordered)[0] == first


def test_thorough_first_quick_later():
    """A holdout search trains the best configs by their mean over the folds."""
    thorough = fit(n_trials=8, cv=5)
    results = thorough.cv_results_
    ranked = np.argsort(-results["mean_test_score"])[:2]
    assert set(np.argsort(-results["split0_test_score"])[:2]) != set(ranked)
    quick = fit(HoldoutSearch, mode="greedy", parents=[thorough.run_id_],
                n_seeds=2)
    assert Counter(tried(quick)) == Counter(tried(thorough)[i] for i in ranked)
    again = fit(mode="greedy", parents=[quick.run_id_, thorough.run_id_],
                n_seeds=2, cv=2)
    assert find_sessions() == [again.run_id_, quick.run_id_, thorough.run_id_]
    assert len(tried(again)) == 2
