"""Scripts started with `uv run --env-file`."""

import os
import shutil
import subprocess
import sys

import pytest

SEARCH = """
import os
import numpy as np
from optuna.distributions import FloatDistribution
from rehone import HoldoutSearch, RayConfig
from toys import SCRIPTED, Scripted

assert os.environ["FROM_ENV_FILE"] == "yes"
HoldoutSearch(Scripted(), {"final": FloatDistribution(0, 1)}, n_trials=2,
              steps=SCRIPTED, ray_config=RayConfig(os.environ["ADDRESS"], "ray")
              ).fit(np.zeros((20, 1)), np.zeros(20))
print("it ran")
"""
TASK = """
from rehone._locations import RayConfig, connect

connect(RayConfig("local"))
import ray

print("it ran", ray.get(ray.remote(lambda: 1).remote(), timeout=8))
"""


def uv_run(folder, script, **environment):
    """Run ``script`` as a project whose env file git ignores."""
    (folder / "train.py").write_text(script)
    (folder / "prod.env").write_text("FROM_ENV_FILE=yes\n")
    (folder / ".gitignore").write_text("prod.env\n")
    (folder / "pyproject.toml").write_text(
        '[project]\nname = "user"\nversion = "1"\nrequires-python = ">=3.11"\n')
    subprocess.run(["git", "init", "-q"], cwd=folder, check=True)
    settings = {k: v for k, v in os.environ.items()
                if k not in ("RAY_ENABLE_UV_RUN_RUNTIME_ENV", "RAY_ADDRESS")}
    # The project uses this environment, so nothing is installed
    settings |= {"UV_PROJECT_ENVIRONMENT": sys.prefix, **environment}
    return subprocess.run(
        ["uv", "run", "--no-sync", "--env-file", "prod.env", "python",
         "train.py"], cwd=folder, env=settings, capture_output=True, text=True,
        timeout=100)


pytestmark = pytest.mark.skipif(shutil.which("uv") is None, reason="needs uv")


def test_local_ray(store, tmp_path, no_ray):
    result = uv_run(tmp_path, SEARCH, ADDRESS="local")
    assert "it ran" in result.stdout, result.stderr


def test_separate_cluster(store, tmp_path, other_cluster):
    result = uv_run(tmp_path, SEARCH, ADDRESS="auto")
    assert "it ran" in result.stdout, result.stderr


def test_the_users_own_setting_is_kept(store, tmp_path, no_ray):
    """Also shows that the tests above would fail without rehone's setting."""
    result = uv_run(tmp_path, TASK, RAY_ENABLE_UV_RUN_RUNTIME_ENV="1")
    assert "it ran" not in result.stdout
    assert "GetTimeoutError" in result.stderr or "prod.env" in result.stderr
