"""Finding and reading earlier sessions in MLflow, without Ray."""

import json
import os
import subprocess
import sys

import mlflow
import pytest
from mlflow.exceptions import MlflowException
from mlflow.tracking import MlflowClient
from optuna.distributions import FloatDistribution as Float
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from rehone import MLflowConfig, _locations, _recording, find_sessions
from rehone._seeds import read_parents
from rehone._trials import TrialRecord

TRIAL = TrialRecord({"x": 0.5}, [(30, 0.9)], True, "completed")
MODEL = "library.Model"


def record(label=None, trials=(TRIAL,), error=None, experiment="0", **tags):
    """A session as a search leaves it. Returns its run ID."""
    tags = {"rehone.session": "HoldoutSearch", "rehone.model_type": MODEL,
            **tags}
    if label is not None:
        tags["rehone.data_label"] = label
    try:
        with _recording.session(
                MlflowClient(), experiment, space={"x": Float(0, 1)},
                settings={}, tags=tags) as session:
            for trial in trials:
                session.add(trial)
            if error:
                raise error
    except (KeyboardInterrupt, RuntimeError):
        pass
    return session.run_id


def experiments():
    return [e.name for e in MlflowClient().search_experiments()]


# find_sessions

def test_by_label(store):
    prod = [record("prod"), record("sample"), record("prod"), record()]
    assert find_sessions(data_label="prod") == [prod[2], prod[0]]
    assert find_sessions() == prod[::-1]
    assert find_sessions(data_label="none") == []


@pytest.mark.parametrize("label", ["it's", 'a "b"', "50%", "`"])
def test_label_with_quotes(label, store):
    record("other")
    assert find_sessions(data_label=label) == []
    run_id = record(label)
    assert find_sessions(data_label=label) == [run_id]


def test_label_that_is_no_text(store):
    """`fit` records it as text."""
    run_id = record("2026")
    assert find_sessions(data_label=2026) == [run_id]


def test_other_runs(store):
    record(error=RuntimeError())
    record(error=KeyboardInterrupt())
    with mlflow.start_run():
        pass
    client = MlflowClient()
    client.create_run("0", tags={"rehone.session": "HoldoutSearch"})
    assert find_sessions() == []
    run_id = record()
    assert len(client.search_runs(["0"])) == 8  # four of them trials
    assert find_sessions() == [run_id]


def test_nothing_recorded_yet(store):
    assert find_sessions(MLflowConfig(experiment_name="new")) == []
    assert experiments() == ["Default"]


def test_new_local_store(store, monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)
    assert find_sessions(MLflowConfig("sqlite:///new.db")) == []


def test_another_artifact_location(store):
    number = MlflowClient().create_experiment("a", "file:///tmp/none")
    client = MlflowClient()
    run = client.create_run(number, tags={"rehone.session": "HoldoutSearch"})
    client.set_terminated(run.info.run_id)
    config = MLflowConfig(experiment_name="a", artifact_location="s3://b/y")
    assert find_sessions(config) == [run.info.run_id]


def test_experiment_from_the_environment(store, monkeypatch):
    run_id = record(experiment=MlflowClient().create_experiment("churn"))
    assert find_sessions() == []
    monkeypatch.setenv("MLFLOW_EXPERIMENT_NAME", "churn")
    assert find_sessions() == [run_id]


def test_many_sessions(store, monkeypatch):
    """Two to a page, instead of MLflow's 1000."""
    search_runs = MlflowClient.search_runs
    pages = []

    def small_pages(self, *args, **options):
        pages.append(options["page_token"])
        return search_runs(self, *args, max_results=2, **options)

    run_ids = [record(trials=()) for _ in range(5)]
    monkeypatch.setattr(MlflowClient, "search_runs", small_pages)
    assert find_sessions() == run_ids[::-1]
    assert len(pages) == 3


def test_by_model(store):
    """Whatever its settings are."""
    forest = "sklearn.ensemble._forest.RandomForestClassifier"
    a, _, b = (record("prod", **{"rehone.model_type": forest}), record("prod"),
               record("sample", **{"rehone.model_type": forest}))
    model = RandomForestClassifier(7)
    assert find_sessions(estimator=model) == [b, a]
    assert find_sessions(data_label="prod", estimator=model) == [a]
    assert find_sessions(estimator=LogisticRegression()) == []


def test_by_pipeline(store):
    def pipeline(name="model", model=LogisticRegression()):
        return Pipeline([("scale", StandardScaler()),
                         (name, model)])

    run_id = record(**{
        "rehone.model_type": _recording.model_type(pipeline())})
    record(**{"rehone.model_type": _recording.model_type(LogisticRegression())})
    assert find_sessions(estimator=pipeline(
        model=LogisticRegression(C=2))) == [run_id]
    assert find_sessions(estimator=pipeline("other")) == []
    assert find_sessions(estimator=pipeline(
        model=RandomForestClassifier())) == []


@pytest.mark.parametrize("estimator", [
    LogisticRegression, Pipeline, "LogisticRegression"])
def test_not_a_model(estimator, store):
    with pytest.raises(ValueError, match="estimator must be a model"):
        find_sessions(estimator=estimator)


def test_does_not_import_ray(store):
    code = ("import sys, rehone; from sklearn.svm import SVC; "
            "rehone.find_sessions(estimator=SVC()); "
            "sys.exit('ray' in sys.modules)")
    assert subprocess.run([sys.executable, "-c", code]).returncode == 0


# Reading parents

def read(*run_ids, model_type=MODEL):
    server = _locations.tracking(_locations.MLflowConfig())
    return read_parents(run_ids, server, model_type)


def test_parents(store):
    failed = TrialRecord({"x": 0.1}, outcome="failed", error="x")
    pruned = TrialRecord({"x": 0.2}, [(10, 0.95)], outcome="pruned")
    a, b = record(trials=[TRIAL, failed, pruned]), record()
    parents, messages = read(b, a)
    assert [p.run_id for p in parents] == [b, a] and not messages
    assert [(t["config"], t["outcome"], t["score"])
            for t in parents[1].trials] == [
        ({"x": 0.5}, "completed", 0.9), ({"x": 0.1}, "failed", None),
        ({"x": 0.2}, "pruned", None)]


def test_parents_that_did_not_finish(store):
    interrupted = record(error=KeyboardInterrupt())
    failed = record(error=RuntimeError())
    running = MlflowClient()
    with _recording.session(running, "0", space={}, settings={},
                            tags={"rehone.session": "HoldoutSearch",
                                  "rehone.model_type": MODEL}) as session:
        session.add(TRIAL)
        parents, _ = read(interrupted, failed, session.run_id)
    assert [len(p.trials) for p in parents] == [1, 1, 0]


@pytest.fixture
def broken(store, monkeypatch):
    """Makes a parent with a mistake, on a server whose address has a
    password."""
    monkeypatch.setattr(_locations, "tracking", lambda config: PasswordIn(store))

    def make(kind):
        if kind == "missing":
            return "0" * 32
        if kind == "invalid":
            return "no such/run"
        client = MlflowClient()
        if kind == "other tool":
            return client.create_run("0").info.run_id
        run_id = client.create_run("0", tags={
            "rehone.session": "HoldoutSearch"}).info.run_id
        if kind != "no file":
            client.log_dict(run_id, {"format": kind, "trials": []},
                            "trials.json")
        return run_id

    return make


class PasswordIn(_locations.Location):
    """A local database, shown as a server with a password."""

    def __init__(self, store):
        super().__init__(store, "config")

    def __str__(self):
        return str(_locations.Location("http://user:pw-8c1f@h:5000", "config"))


@pytest.mark.parametrize("kind, message", [
    ("missing", "does not exist"), ("invalid", "does not exist"),
    ("other tool", "is not a rehone session"), ("no file", "no trials.json"),
    (2, "unknown format 2"), (None, "unknown format None")])
def test_mistakes(broken, kind, message):
    good, run_id = record(), broken(kind)
    with pytest.raises(ValueError, match=message) as error:
        read(good, run_id)
    text = str(error.value)
    assert repr(run_id) in text and "http://***@h:5000" in text
    assert "pw-8c1f" not in text and good not in text


def test_no_connection(store, monkeypatch):
    """MLflow's own error, not one that blames the parent."""
    monkeypatch.setenv("MLFLOW_HTTP_REQUEST_MAX_RETRIES", "0")
    monkeypatch.setenv("MLFLOW_TRACKING_URI", "http://127.0.0.1:9")
    with pytest.raises(MlflowException, match="127.0.0.1"):
        read("0" * 32)


def test_another_model_type(store):
    a, b = record(), record(**{"rehone.model_type": "other.Model"})
    _, messages = read(a, b, b, a)
    [message] = messages
    assert "other.Model" in message and MODEL in message


@pytest.mark.parametrize("before", [None, "true"])
def test_leaves_nothing_behind(store, before, monkeypatch, tmp_path, capfd):
    name = _recording.PROGRESS_BAR
    monkeypatch.setenv(name, before or "")
    if before is None:
        monkeypatch.delenv(name)
    run_id = record()
    temporary = tmp_path / "temporary"
    temporary.mkdir()
    monkeypatch.setattr("tempfile.tempdir", str(temporary))
    mine = mlflow.get_tracking_uri(), dict(os.environ)
    files = {p for p in tmp_path.rglob("*") if p.is_file()}
    capfd.readouterr()
    assert len(read(run_id)[0][0].trials) == 1
    assert capfd.readouterr() == ("", "")
    assert (mlflow.get_tracking_uri(), dict(os.environ)) == mine
    assert {p for p in tmp_path.rglob("*") if p.is_file()} == files
    assert list(temporary.iterdir()) == []


def test_file_that_is_not_json(store):
    client = MlflowClient()
    run_id = client.create_run("0", tags={
        "rehone.session": "HoldoutSearch"}).info.run_id
    client.log_text(run_id, json.dumps("text"), "trials.json")
    with pytest.raises(ValueError, match="unknown format"):
        read(run_id)
    client.log_text(run_id, "{", "trials.json")
    with pytest.raises(ValueError, match="unknown format"):
        read(run_id)
