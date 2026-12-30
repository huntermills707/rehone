"""A separate Ray cluster and MLflow server, with S3-style storage.

The S3 tests need the group `remote`, and those that retrain `integrations`:
`uv run --group remote --group integrations pytest tests/test_remote.py`
"""

import json
import os
import subprocess
import sys
import time
import urllib.request
import zipfile
from pathlib import Path

import pytest
from conftest import free_port
from mlflow.tracking import MlflowClient

MODULE = """
import ray
from toys import Scripted

class MyModel(Scripted):
    def fit(self, X, y, previous=None):
        self.cluster_ = ray.get_runtime_context().gcs_address
        return super().fit(X, y, previous)
"""
SCRIPT = """
import sys
wheel, server, artifacts, storage = sys.argv[1:]
sys.path.insert(0, wheel)

import numpy as np
import ray
from mymodels import MyModel
from optuna.distributions import FloatDistribution
from rehone import HoldoutSearch, MLflowConfig, RayConfig
from toys import SCRIPTED

ray.init("auto", runtime_env={"py_modules": [wheel]})
search = HoldoutSearch(
    MyModel(), {"final": FloatDistribution(0, 1)}, n_trials=4, steps=SCRIPTED,
    mlflow_config=MLflowConfig(server, "remote", artifacts or None),
    ray_config=RayConfig(storage_path=storage),
).fit(np.zeros((50, 2)), np.zeros(50))
print("OUTCOMES", set(search.cv_results_["outcome"]) <= {"completed", "pruned"})
print("CLUSTER", search.best_estimator_.cluster_)
print("RUN", search.run_id_)
"""


def start(command, address, log, **environment):
    """Start a server and wait until it answers."""
    process = subprocess.Popen(
        [sys.executable, "-m", *command], stdout=log, stderr=log,
        env={**os.environ, **environment}, start_new_session=True)
    for _ in range(300):
        try:
            urllib.request.urlopen(address, timeout=1)
            return process
        except OSError:
            assert process.poll() is None, Path(log.name).read_text()
            time.sleep(0.1)
    raise AssertionError(f"{address} does not answer")


def stop(process):
    import psutil

    children = psutil.Process(process.pid).children(recursive=True)
    for one in (*children, process):
        one.terminate()
    process.wait(20)


@pytest.fixture
def mlflow_server(store, tmp_path):
    port = free_port()
    with open(tmp_path / "server.log", "w") as log:
        process = start(
            ["mlflow", "server", "--port", str(port), "--workers", "1",
             "--backend-store-uri", store,
             "--artifacts-destination", str(tmp_path / "served")],
            f"http://127.0.0.1:{port}/health", log)
    yield f"127.0.0.1:{port}"
    stop(process)


def search(tmp_path, server, artifacts, storage, **environment):
    wheel = tmp_path / "dist" / "mymodels-1.0-py3-none-any.whl"
    wheel.parent.mkdir()
    with zipfile.ZipFile(wheel, "w") as file:
        info = "mymodels-1.0.dist-info"
        file.writestr("mymodels.py", MODULE)
        file.writestr(f"{info}/METADATA",
                      "Metadata-Version: 2.1\nName: mymodels\nVersion: 1.0\n")
        file.writestr(f"{info}/WHEEL",
                      "Wheel-Version: 1.0\nRoot-Is-Purelib: true\n"
                      "Tag: py3-none-any\n")
        file.writestr(f"{info}/RECORD", "")
    (tmp_path / "code").mkdir()
    (tmp_path / "code" / "train.py").write_text(SCRIPT)
    result = subprocess.run(
        [sys.executable, "code/train.py", str(wheel),
         f"http://user:pw-8c1f@{server}", artifacts, storage],
        capture_output=True, text=True, timeout=100,
        env={**os.environ, **environment})
    assert result.returncode == 0, result.stdout[-2000:] + result.stderr[-3000:]
    assert "OUTCOMES True" in result.stdout
    assert "user:" not in result.stdout and "pw-8c1f" not in result.stdout
    values = dict(line.split(" ", 1) for line in result.stdout.splitlines()
                  if line.startswith(("CLUSTER", "RUN")))
    return values["CLUSTER"], values["RUN"]


def test_separate_cluster_and_server(store, other_cluster, mlflow_server,
                                     tmp_path):
    storage = tmp_path / "ray-files"
    cluster, run_id = search(tmp_path, mlflow_server, "", str(storage))
    assert cluster == other_cluster
    [file] = (tmp_path / "served").rglob("trials.json")
    assert run_id in file.parts
    assert len(json.loads(file.read_text())["trials"]) == 4
    # The password is not in MLflow or in any file of Ray's
    files = [p for p in storage.rglob("*") if p.is_file()]
    assert len(files) > 4
    for path in (*files, tmp_path / "mlflow.db", file):
        assert b"pw-8c1f" not in path.read_bytes(), path


@pytest.fixture
def s3(tmp_path):
    boto3 = pytest.importorskip("boto3")
    pytest.importorskip("moto.server")
    port = free_port()
    settings = {"AWS_ACCESS_KEY_ID": "test", "AWS_SECRET_ACCESS_KEY": "test",
                "AWS_DEFAULT_REGION": "us-east-1",
                "AWS_ENDPOINT_URL": f"http://127.0.0.1:{port}",
                "MLFLOW_S3_ENDPOINT_URL": f"http://127.0.0.1:{port}"}
    with open(tmp_path / "s3.log", "w") as log:
        process = start(["moto.server", "-p", str(port)],
                        settings["AWS_ENDPOINT_URL"], log)
    with pytest.MonkeyPatch.context() as patch:
        for name, value in settings.items():
            patch.setenv(name, value)
        client = boto3.client("s3")
        client.create_bucket(Bucket="models")
        yield client
    stop(process)


def test_s3(store, s3, other_cluster, mlflow_server, tmp_path):
    """`s3` comes before the cluster, whose workers need its settings."""
    _, run_id = search(tmp_path, mlflow_server, "s3://models/remote",
                       "s3://models/ray")
    keys = [o["Key"] for o in s3.list_objects_v2(Bucket="models")["Contents"]]
    [key] = [k for k in keys if k.endswith("trials.json")]
    assert key.startswith("remote/") and run_id in key
    body = s3.get_object(Bucket="models", Key=key)["Body"].read()
    assert len(json.loads(body)["trials"]) == 4
    assert any(k.startswith(f"ray/rehone-{run_id}/") for k in keys)


RETRAIN = """
import json
import sys
kind, mode, library, month, server, artifacts, storage = sys.argv[1:]

import numpy as np
from mlflow.tracking import MlflowClient
from optuna.distributions import FloatDistribution, IntDistribution
from sklearn.metrics import get_scorer
from rehone import (
    CVSearch, HoldoutSearch, MLflowConfig, RayConfig, _recording, find_sessions)

if library == "lightgbm":
    from lightgbm import LGBMClassifier
    model = LGBMClassifier(n_estimators=40, verbose=-1)
else:
    from xgboost import XGBClassifier
    model = XGBClassifier(n_estimators=40)

def other_config(model, X, y):
    # Lets the greedy search prefer another config than its parent's
    return get_scorer("roc_auc")(model, X, y) - (
        model.learning_rate == parents_best)


def located(fetch, config):
    # The final fit, which also says where it ran
    import ray
    from rehone._trials import _refit

    model = ray.cloudpickle.loads(_refit(fetch, config))
    model.cluster_ = ray.get_runtime_context().gcs_address
    return ray.cloudpickle.dumps(model)


read_trials = _recording.read_trials

def watched(client, run_id):
    if "ray" in sys.modules:
        print("RAY CAME FIRST")
    trials = read_trials(client, run_id)
    print("READ", run_id, client.get_run(run_id).info.artifact_uri)
    return trials

_recording.read_trials = watched

random = np.random.default_rng(int(month))
X = random.normal(size=(400, 4))
y = (X[:, 0] + int(month) * X[:, 1] + random.normal(size=400) > 0).astype(int)
where = MLflowConfig(server, "churn", artifacts or None)
parents = find_sessions(where, "prod")
scoring = "roc_auc"
if mode == "greedy":
    parents_best = json.loads(MlflowClient(server).get_run(parents[0])
                              .data.params["best_params"])["learning_rate"]
    scoring = other_config
if kind == "CVSearch":
    Search, options = CVSearch, {"cv": 3}
else:
    # Pruning could leave the first session a single trial to reuse
    Search = HoldoutSearch
    options = {"enable_pruning": False if mode == "fresh" else None}
search = Search(
    model, {"learning_rate": FloatDistribution(0.01, 0.3, log=True),
            "max_depth": IntDistribution(2, 6)},
    n_trials=6, n_seeds=2, mode=mode, parents=parents, scoring=scoring,
    **options, max_concurrent_trials=2, mlflow_config=where, data_label="prod",
    ray_config=RayConfig("auto", storage)).fit(X, y)
search.best_estimator_.predict(X)
print("RUN", search.run_id_, len(search.cv_results_["params"]))
if mode == "greedy":
    from rehone import _trials

    _trials._refit = located
    result = search.challenger(X[:100], y[:100])
    assert result.incumbent.learning_rate == parents_best
    assert result.estimator.learning_rate != parents_best
    print("COMPARED", result.parent_run_id, result.incumbent.cluster_)
"""


@pytest.mark.parametrize("library, stored", [
    ("lightgbm", "served"), ("lightgbm", "s3"), ("xgboost", "s3")])
def test_retraining(library, stored, store, tmp_path, request):
    """Four months, each a process of its own, as a scheduled job would be.

    The third is cross-validated, and a parent of the greedy holdout search,
    which is then compared with its best config."""
    pytest.importorskip(library)
    if stored == "s3":
        request.getfixturevalue("s3")  # before the cluster, as below
    cluster = request.getfixturevalue("other_cluster")
    server = request.getfixturevalue("mlflow_server")
    artifacts, storage = (("s3://models/churn", "s3://models/ray")
                          if stored == "s3" else ("", str(tmp_path / "files")))
    (tmp_path / "code").mkdir()
    (tmp_path / "code" / "retrain.py").write_text(RETRAIN)
    earlier = []
    for month, (kind, mode, trials) in enumerate([
            ("HoldoutSearch", "fresh", 6), ("HoldoutSearch", "warm", 6),
            ("CVSearch", "warm", 6), ("HoldoutSearch", "greedy", 2)]):
        result = subprocess.run(
            [sys.executable, "code/retrain.py", kind, mode, library,
             str(month), f"http://user:pw-8c1f@{server}", artifacts, storage],
            capture_output=True, text=True, timeout=100, env=dict(os.environ))
        assert result.returncode == 0, (
            result.stdout[-2000:] + result.stderr[-3000:])
        assert "RAY CAME FIRST" not in result.stdout
        assert "pw-8c1f" not in result.stdout + result.stderr
        lines = [line.split() for line in result.stdout.splitlines()]
        read = [line[1:] for line in lines if line[:1] == ["READ"]]
        assert [run_id for run_id, _ in read] == earlier[::-1]
        place = "s3://models/churn/" if stored == "s3" else "mlflow-artifacts:"
        assert all(address.startswith(place) for _, address in read)
        [(run_id, number)] = [line[1:] for line in lines if line[:1] == ["RUN"]]
        assert int(number) == trials
        client = MlflowClient(store)
        assert client.get_run(run_id).data.tags["rehone.session"] == kind
        origins = [run.data.tags.get("rehone.parent") for run in
                   client.search_runs(
                       [client.get_experiment_by_name("churn").experiment_id],
                       f"tags.mlflow.parentRunId = '{run_id}'")]
        named = [o for o in origins if o]
        assert len(named) == (2 if earlier else 0) and set(named) <= set(earlier)
        # The newest session comes first, so its best config is always reused
        assert not earlier or earlier[-1] in named
        earlier.append(run_id)
    [compared] = [line[1:] for line in lines if line[:1] == ["COMPARED"]]
    assert compared == [earlier[-2], cluster]
    run = client.get_run(run_id)
    assert run.info.status == "FINISHED"
    assert run.data.tags["rehone.incumbent"] == earlier[-2]
    assert run.data.metrics["challenger_gain"] > 0
