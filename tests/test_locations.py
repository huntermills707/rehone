"""Choosing where trials run and sessions are stored."""

import dataclasses
import subprocess
import sys

import mlflow
import pytest
from mlflow.exceptions import MlflowException
from mlflow.tracking import MlflowClient

from rehone import HoldoutSearch, MLflowConfig, RayConfig, _locations
from rehone._locations import (
    CONFIG, CONNECTION, DEFAULT, ENVIRONMENT, connect, storage_path, tracking,
    without_credentials,
)


def experiment(config=MLflowConfig()):
    """What a search would use: ID, name, source, artifact location, source."""
    client = MlflowClient(tracking(config).value)
    number, name, artifacts = _locations.experiment(config, client)
    assert client.get_experiment(number).name == name.value
    return name.value, name.source, artifacts.value, artifacts.source


def test_importing_rehone_imports_none_of_the_three():
    code = ("import sys, rehone; "
            "sys.exit(bool({'ray', 'optuna', 'mlflow'} & set(sys.modules)))")
    assert subprocess.run([sys.executable, "-c", code]).returncode == 0


@pytest.mark.parametrize("config", [MLflowConfig("x"), RayConfig("x")])
def test_configs_are_immutable(config):
    with pytest.raises(dataclasses.FrozenInstanceError):
        config.address = "y"


@pytest.mark.parametrize("address, shown", [
    ("http://user:secret@mlflow:5000", "http://***@mlflow:5000"),
    ("postgresql://user:sec/r?et@db/mlflow?password=secret",
     "postgresql://***@db/mlflow"),
    ("http://mlflow:5000/path?token=secret", "http://mlflow:5000/path"),
    ("s3://bucket/path", "s3://bucket/path"),
    ("127.0.0.1:6379", "127.0.0.1:6379"),
    ("/some/folder", "/some/folder"),
])
def test_credentials_are_not_shown(address, shown):
    assert without_credentials(address) == shown


def test_paths_as_objects(tmp_path):
    config = RayConfig(storage_path=tmp_path / "x")
    assert str(tmp_path / "x") in repr(config)
    assert storage_path(config).value == str(tmp_path / "x")


def test_a_search_does_not_show_credentials():
    config = MLflowConfig("http://user:pw@h:5000", "a")
    shown = "MLflowConfig(tracking_uri='http://***@h:5000', " \
            "experiment_name='a', artifact_location=None)"
    assert repr(config) == shown
    search = HoldoutSearch(None, {}, mlflow_config=config)
    assert "pw" not in repr(search) + search._repr_html_()


# MLflow

def test_mlflows_own_login_is_not_in_its_errors(store, monkeypatch):
    monkeypatch.setenv("MLFLOW_TRACKING_USERNAME", "user")
    monkeypatch.setenv("MLFLOW_TRACKING_PASSWORD", "pw-8c1f")
    monkeypatch.setenv("MLFLOW_HTTP_REQUEST_MAX_RETRIES", "0")
    with pytest.raises(MlflowException) as error:
        experiment(MLflowConfig("http://127.0.0.1:9"))
    assert "pw-8c1f" not in str(error.value)


def test_tracking_address(store, monkeypatch):
    assert tracking(MLflowConfig()) == _locations.Location(store, ENVIRONMENT)
    assert tracking(MLflowConfig("sqlite:///other.db")) == (
        _locations.Location("sqlite:///other.db", CONFIG))
    monkeypatch.delenv("MLFLOW_TRACKING_URI")
    default = tracking(MLflowConfig())
    assert default.source == DEFAULT
    assert default.value.startswith("sqlite:///")


def test_default_experiment(store):
    name, source, _, artifacts = experiment()
    assert (name, source, artifacts) == ("Default", DEFAULT, DEFAULT)


def test_experiment_from_the_environment(store, monkeypatch):
    monkeypatch.setenv("MLFLOW_EXPERIMENT_NAME", "from-env")
    assert experiment()[:2] == ("from-env", ENVIRONMENT)
    assert experiment(MLflowConfig(experiment_name="mine"))[:2] == (
        "mine", CONFIG)


def test_experiment_chosen_in_code_wins_over_the_name(store, monkeypatch):
    mlflow.set_experiment("churn")
    monkeypatch.setenv("MLFLOW_EXPERIMENT_NAME", "other")
    assert experiment()[:2] == ("churn", ENVIRONMENT)
    # The same server, named explicitly
    assert experiment(MLflowConfig(store))[0] == "churn"
    assert experiment(MLflowConfig(store + "/"))[0] == "churn"


@pytest.mark.parametrize("address, same", [
    ("http://user:pw@h:5000", True), ("http://h:5000/", True),
    ("http://h:5001", False), ("http://h:5000?options=a", False)])
def test_a_login_does_not_make_it_another_server(address, same):
    assert (_locations._server(address)
            == _locations._server("http://h:5000")) == same


def test_experiment_id_belongs_to_its_own_server(store, monkeypatch):
    mlflow.set_experiment("churn")
    other = MLflowConfig("sqlite:///other.db")
    assert experiment(other)[:2] == ("Default", DEFAULT)
    monkeypatch.setenv("MLFLOW_EXPERIMENT_NAME", "by-name")
    assert experiment(other)[:2] == ("by-name", ENVIRONMENT)


def test_relative_artifact_location_used_twice(store, tmp_path):
    config = MLflowConfig(experiment_name="a", artifact_location="artifacts")
    for _ in range(2):
        name, _, location, source = experiment(config)
        assert (name, source) == ("a", CONFIG)
        assert location.removeprefix("file://") == str(tmp_path / "artifacts")


def test_other_artifact_location_is_an_error(store):
    experiment(MLflowConfig(experiment_name="a", artifact_location="s3://b/x"))
    experiment(MLflowConfig(experiment_name="a", artifact_location="s3://b/x/"))
    with pytest.raises(ValueError, match="s3://b/x.*s3://b/y"):
        experiment(MLflowConfig(experiment_name="a",
                                artifact_location="s3://b/y"))


def test_losing_the_race_to_create_an_experiment(store, monkeypatch):
    create = MlflowClient.create_experiment

    def created_by_another(self, *args, **options):
        create(self, *args, **options)
        return create(self, *args, **options)

    monkeypatch.setattr(MlflowClient, "create_experiment", created_by_another)
    assert experiment(MLflowConfig(experiment_name="new"))[0] == "new"


def test_other_errors_from_mlflow_are_raised(store):
    with pytest.raises(MlflowException, match="[Nn]ame"):
        experiment(MLflowConfig(experiment_name=""))


def test_mlflow_settings_are_unchanged(store):
    mlflow.set_experiment("mine")
    before = mlflow.get_tracking_uri(), mlflow.tracking.fluent._get_experiment_id()
    experiment(MLflowConfig("sqlite:///other.db", "b"))
    assert before == (mlflow.get_tracking_uri(),
                      mlflow.tracking.fluent._get_experiment_id())


# Ray

def test_storage_path(store, monkeypatch, tmp_path):
    assert storage_path(RayConfig()).source == DEFAULT
    assert storage_path(RayConfig(storage_path="files")) == (
        _locations.Location(str(tmp_path / "files"), CONFIG))
    assert storage_path(RayConfig(storage_path="s3://b/x")).value == "s3://b/x"
    monkeypatch.setenv("RAY_STORAGE", "/from/env")
    assert storage_path(RayConfig()) == (
        _locations.Location("/from/env", ENVIRONMENT))


def test_existing_connection(store, ray_cluster):
    location = connect(RayConfig())
    assert location.source == CONNECTION
    assert connect(RayConfig(location.value)) == location
    assert connect(RayConfig("auto")) == location  # connected by the user
    with pytest.raises(ValueError, match=f"'other:1'.*{location.value}"):
        connect(RayConfig("other:1"))
    assert ray_cluster.is_initialized()


def test_ray_client_is_refused(store, no_ray, monkeypatch):
    with pytest.raises(ValueError, match="ray://"):
        connect(RayConfig("ray://host:10001"))
    monkeypatch.setenv("RAY_ADDRESS", "ray://host:10001")
    for address in (None, "auto"):
        with pytest.raises(ValueError, match="ray://"):
            connect(RayConfig(address))
    assert not no_ray.is_initialized()


def test_own_cluster(store, no_ray, other_cluster, monkeypatch):
    """`"auto"`, twice, then the environment."""
    first = connect(RayConfig("auto"))
    assert first == _locations.Location(other_cluster, CONFIG)
    assert connect(RayConfig("auto")).value == first.value
    no_ray.shutdown()
    monkeypatch.setenv("RAY_ADDRESS", first.value)
    assert connect(RayConfig()) == _locations.Location(
        first.value, ENVIRONMENT)


def test_ray_keeps_its_hands_off_print(no_ray):
    """Also if the user starts Ray, whose workers print, before a search."""
    code = """
import builtins, time
import rehone, ray
before = print
ray.init("local", num_cpus=1, include_dashboard=False)
ray.get(ray.remote(lambda: print("from a worker")).remote())
time.sleep(1)
from ray.experimental import tqdm_ray
tqdm_ray.instance()  # what shows a worker's output
assert builtins.print is before
"""
    subprocess.run([sys.executable, "-c", code], check=True, timeout=60)
