"""A separate Ray cluster and MLflow server, with S3-style storage.

The S3 test needs boto3 and moto, which are not in the test groups:
`uv run --with boto3 --with "moto[server]" pytest tests/test_remote.py`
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
