import os
import shutil
import socket
import subprocess
import sys
import tempfile
import time
from pathlib import Path

# Before anything imports Ray: the workers use this interpreter
os.environ.setdefault("RAY_ENABLE_UV_RUN_RUNTIME_ENV", "0")
# They also import the made-up models
os.environ["PYTHONPATH"] = os.path.dirname(__file__)

import pytest
from sklearn.datasets import make_classification, make_regression
from toys import CountingScaler, MadeUpBooster


@pytest.fixture(autouse=True)
def empty_logs():
    MadeUpBooster.log.clear()
    CountingScaler.log.clear()


@pytest.fixture(scope="session")
def regression():
    return make_regression(200, 5, noise=5, random_state=0)


@pytest.fixture(scope="session")
def three_classes():
    """600 rows, 3 classes."""
    return make_classification(600, 10, n_informative=6, n_classes=3,
                               random_state=0)


@pytest.fixture(scope="session")
def ray_folder():
    """A folder for Ray's own files. Socket paths must stay short."""
    folder = tempfile.mkdtemp(prefix="rehone-", dir="/tmp")
    with pytest.MonkeyPatch.context() as patch:
        patch.setenv("RAY_TMPDIR", folder)
        yield folder
        import ray

        ray.shutdown()
    shutil.rmtree(folder, ignore_errors=True)


@pytest.fixture
def ray_cluster(ray_folder):
    """A local Ray with 4 CPUs, shared by the tests that need one."""
    import ray

    if not ray.is_initialized():
        ray.init("local", num_cpus=4, include_dashboard=False,
                 object_store_memory=500_000_000)
    return ray


@pytest.fixture
def no_ray(ray_folder):
    """No connection to Ray, before and after the test."""
    import ray

    ray.shutdown()
    yield ray
    ray.shutdown()


@pytest.fixture
def other_cluster(no_ray):
    """A Ray cluster in processes of its own, which `"auto"` finds.

    Returns its address. `ray stop` would end every Ray on this machine, so
    only the process started here is ended.
    """
    port = free_port()
    process = subprocess.Popen(
        [sys.executable, "-m", "ray.scripts.scripts", "start", "--head",
         f"--port={port}", "--num-cpus=2", "--include-dashboard=false",
         "--object-store-memory=200000000", "--block"],
        stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    current = Path(os.environ["RAY_TMPDIR"], "ray", "ray_current_cluster")
    try:
        for _ in range(300):
            if current.exists() and current.read_text().endswith(f":{port}"):
                break
            assert process.poll() is None, "the cluster ended"
            time.sleep(0.1)
        yield current.read_text()
    finally:
        no_ray.shutdown()
        process.terminate()
        process.wait(30)
        # Or the next search would wait for this cluster
        current.unlink(missing_ok=True)


def free_port():
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        return probe.getsockname()[1]


@pytest.fixture(scope="session")
def empty_database(tmp_path_factory):
    from mlflow.tracking import MlflowClient

    path = tmp_path_factory.mktemp("mlflow") / "mlflow.db"
    with pytest.MonkeyPatch.context() as patch:
        # The default experiment stores its files in the working folder
        patch.chdir(path.parent)
        MlflowClient(f"sqlite:///{path}").search_experiments()
    return path


@pytest.fixture
def store(tmp_path, monkeypatch, empty_database):
    """An empty folder as the working folder, with its own MLflow database.

    Returns the database's address, which the environment names too.
    """
    import mlflow
    from mlflow.tracking import _tracking_service, fluent

    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(fluent, "_active_experiment_id", None)
    monkeypatch.setattr(_tracking_service.utils, "_tracking_uri", None)
    for name in ("MLFLOW_EXPERIMENT_ID", "MLFLOW_EXPERIMENT_NAME",
                 "RAY_ADDRESS", "RAY_STORAGE"):
        # Set first, so that a test's own changes are undone as well
        monkeypatch.setenv(name, "")
        monkeypatch.delenv(name)
    shutil.copy(empty_database, "mlflow.db")
    address = f"sqlite:///{tmp_path}/mlflow.db"
    monkeypatch.setenv("MLFLOW_TRACKING_URI", address)
    assert mlflow.get_tracking_uri() == address
    return address
