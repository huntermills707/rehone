"""What a search leaves behind in MLflow."""

import json
import os
import threading
import time

import mlflow
import numpy as np
import pytest
from mlflow.exceptions import MlflowException
from mlflow.tracking import MlflowClient
from optuna.distributions import CategoricalDistribution as Choice
from optuna.distributions import FloatDistribution as Float
from optuna.distributions import IntDistribution as Int
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import ShuffleSplit
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from toys import SCRIPTED, Scripted

from rehone import HoldoutSearch, RayConfig, _recording

X = np.random.default_rng(0).normal(size=(60, 3))
Y = (X[:, 0] > 0).astype(int)
SPACE = {"final": Float(0, 1)}

pytestmark = [pytest.mark.usefixtures("ray_cluster", "store"),
              pytest.mark.filterwarnings("ignore")]


def fit(estimator=None, space=SPACE, **options):
    options = {"n_trials": 4, "random_state": 0,
               "ray_config": RayConfig(storage_path="ray"), **options}
    if estimator is None:
        options["steps"] = SCRIPTED
    return HoldoutSearch(Scripted() if estimator is None else estimator, space, **options).fit(X, Y)


def sessions():
    return MlflowClient().search_runs(["0"], "tags.rehone.session != ''")


def children(run_id):
    """A session's trials, the first one first."""
    return MlflowClient().search_runs(
        ["0"], f"tags.mlflow.parentRunId = '{run_id}'",
        order_by=["attributes.start_time ASC"])


def trials_file(run_id):
    path = mlflow.artifacts.download_artifacts(
        run_id=run_id, artifact_path="trials.json")
    with open(path) as file:
        return json.load(file)


def test_session():
    split = ShuffleSplit(n_splits=1, random_state=3)
    search = fit(data_label="prod", scoring="r2", validation=split)
    [run] = sessions()
    assert run.info.run_id == search.run_id_
    assert run.info.status == "FINISHED"
    assert run.data.tags["rehone.data_label"] == "prod"
    assert run.data.tags["rehone.model_type"] == "toys.Scripted"
    assert run.data.metrics["best_score"] == search.best_score_
    params = run.data.params
    assert json.loads(params["best_params"]) == search.best_params_
    assert params["scoring"] == "r2"
    assert params["validation"] == repr(split)
    assert params["n_trials"] == "4"
    assert (params["n_rows"], params["n_columns"]) == ("60", "3")
    # Every parameter, also those at their default
    assert "length=30" in params["estimator"]


def test_trials():
    search = fit(Scripted(length=60), steps=SCRIPTED, n_trials=8,
                 max_concurrent_trials=1)
    client = MlflowClient()
    runs = children(search.run_id_)
    results = search.cv_results_
    assert [r.data.tags["rehone.outcome"] for r in runs] == (
        list(results["outcome"]))
    assert {"completed", "pruned"} == set(results["outcome"])
    for run, config, steps in zip(runs, results["params"], results["steps"]):
        assert run.info.status == "FINISHED"
        assert run.data.params == {"final": str(config["final"])}
        assert run.data.tags["rehone.steps"] == str(int(steps))
        history = client.get_metric_history(run.info.run_id, "score")
        assert {m.step: m.value for m in history} == {
            step: config["final"] for step in (10, 30, 60) if step <= steps}
    file = trials_file(search.run_id_)
    assert file["format"] == 1
    assert list(file["space"]) == ["final"]
    assert [t["config"] for t in file["trials"]] == results["params"]
    assert [t["outcome"] for t in file["trials"]] == list(results["outcome"])
    assert [t["steps"] for t in file["trials"]] == list(results["steps"])
    for trial in file["trials"]:
        completed = trial["outcome"] == "completed"
        assert trial["score"] == (trial["last_score"] if completed else None)


def test_random_forest():
    search = fit(RandomForestClassifier(5), {"max_depth": Int(1, 5)},
                 n_trials=1)
    [run] = children(search.run_id_)
    [score] = MlflowClient().get_metric_history(run.info.run_id, "score")
    assert (score.step, score.value) == (0, search.best_score_)
    assert run.data.tags["rehone.steps"] == "unknown"
    assert trials_file(search.run_id_)["trials"][0]["steps"] is None


def test_types_and_tuples():
    space = {"hidden_layer_sizes": Choice([(5, 3)]), "batch_size": Int(8, 8),
             "alpha": Float(0.5, 0.5), "activation": Choice(["tanh"]),
             "nesterovs_momentum": Choice([False])}
    search = fit(MLPClassifier(), space, n_trials=1, max_iter=10)
    assert search.best_params_["hidden_layer_sizes"] == (5, 3)
    [trial] = trials_file(search.run_id_)["trials"]
    expected = {"hidden_layer_sizes": [5, 3], "batch_size": 8, "alpha": 0.5,
                "activation": "tanh", "nesterovs_momentum": False}
    assert trial["config"] == expected
    assert [type(v) for v in trial["config"].values()] == [
        type(v) for v in expected.values()]


def test_model_type_of_a_pipeline():
    pipeline = Pipeline([("scale", StandardScaler()), ("no", "passthrough"),
                         ("model", RandomForestClassifier())])
    assert _recording.model_type(pipeline) == (
        "scale=sklearn.preprocessing._data.StandardScaler, no=passthrough, "
        "model=sklearn.ensemble._forest.RandomForestClassifier")


def test_long_description_is_not_shortened():
    text = _recording.describe(Pipeline(
        [(f"stage{i}", Scripted()) for i in range(30)]))
    assert text.count("early=None") == 30


def test_all_trials_fail():
    with pytest.raises(RuntimeError, match="told to fail"):
        fit(Scripted(fail=True), steps=SCRIPTED)
    [run] = sessions()
    assert run.info.status == "FAILED"
    trials = children(run.info.run_id)
    assert [t.info.status for t in trials] == ["FAILED"] * 4
    assert all("told to fail" in t.data.tags["rehone.error"] for t in trials)
    assert [t["outcome"] for t in trials_file(run.info.run_id)["trials"]] == [
        "failed"] * 4


@pytest.mark.parametrize("outcome", ["completed", "pruned", "failed"])
def test_mlflow_cannot_be_written_to(outcome, monkeypatch):
    """The search stops soon, and raises MLflow's own error."""
    log_batch = MlflowClient.log_batch

    def broken(self, run_id, *args, tags=(), **options):
        if any(tag.value == outcome for tag in tags):
            raise MlflowException("the disk is full")
        return log_batch(self, run_id, *args, tags=tags, **options)

    monkeypatch.setattr(MlflowClient, "log_batch", broken)
    space = {"final": Float(0, 1), "fail": Choice([outcome == "failed"])}
    with pytest.raises(MlflowException, match="the disk is full"):
        fit(Scripted(length=60), space, steps=SCRIPTED, n_trials=30,
            max_concurrent_trials=1)
    [run] = sessions()
    assert run.info.status == "FAILED"
    assert len(children(run.info.run_id)) < 10


def test_artifacts_cannot_be_written(monkeypatch):
    """Found before any trial runs."""
    def broken(*args):
        raise OSError("no such bucket")

    monkeypatch.setattr(MlflowClient, "log_dict", broken)
    with pytest.raises(OSError, match="no such bucket"):
        fit()
    [run] = sessions()
    assert run.info.status == "FAILED"
    assert not children(run.info.run_id)


def test_recorded_while_other_trials_run(monkeypatch):
    add = _recording.Session.add
    seen = []

    def watched(self, trial):
        add(self, trial)
        seen.append(len(children(self.run_id)))

    monkeypatch.setattr(_recording.Session, "add", watched)
    fit(max_concurrent_trials=1)
    assert seen == [1, 2, 3, 4]


def test_verbose_is_not_recorded():
    run = MlflowClient().get_run(fit(verbose=1).run_id_)
    assert "n_trials" in run.data.params
    assert "verbose" not in run.data.params


def test_locations_are_printed_first(capsys):
    fit(n_trials=1, verbose=1)
    output = capsys.readouterr().out
    lines = output.splitlines()
    names = ["MLflow server: sqlite", "Experiment: Default", "Artifact loc",
             "Ray address: ", "Ray storage path: "]
    sources = ["environment", "default", "default", "existing connection",
               "config"]
    for line, name, source in zip(lines, names, sources):
        assert line.startswith(name)
        assert line.endswith(f"({source})")
    assert output.index("Ray storage path") < output.index("trial_")


@pytest.mark.parametrize("before", [None, "false"])
def test_no_links_from_mlflow(before, monkeypatch):
    """Also when two searches end a run at the same time."""
    name = _recording.NO_LINKS
    monkeypatch.setenv(name, before or "")
    if before is None:
        monkeypatch.delenv(name)
    during = []

    class Client:
        def set_terminated(self, run_id, status):
            time.sleep(run_id)
            during.append(os.environ[name])

    threads = [threading.Thread(target=_recording._end,
                                args=(Client(), wait, "FINISHED"))
               for wait in (0.3, 0.6)]
    for thread in threads:
        thread.start()
        time.sleep(0.1)
    for thread in threads:
        thread.join()
    assert during == ["true", "true"]
    assert os.environ.get(name) == before


def test_steps_are_numbers_in_the_file():
    search = fit(Scripted(length=60), steps=SCRIPTED, n_trials=6,
                 max_iter=np.int64(40), grace_period=np.int64(10),
                 max_concurrent_trials=1)
    steps = [t["steps"] for t in trials_file(search.run_id_)["trials"]]
    assert {type(step) for step in steps} == {int}
    assert len(set(steps)) > 1  # some pruned, some at `max_iter`


def test_mlflow_settings_are_unchanged(store):
    mlflow.set_experiment("mine")
    with mlflow.start_run() as active:
        search = fit(n_trials=1)
        assert mlflow.active_run().info.run_id == active.info.run_id
    assert mlflow.get_tracking_uri() == store
    assert mlflow.get_run(search.run_id_).info.experiment_id == (
        active.info.experiment_id)
