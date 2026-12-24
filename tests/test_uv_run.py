"""Scripts started with `uv run --env-file`."""

import os
import shutil
import subprocess
import sys

import pytest

SCRIPT = """
import os
from rehone._locations import RayConfig, connect

connect(RayConfig(os.environ.get("ADDRESS")))
import ray

@ray.remote
def where():
    return os.getcwd()

print("ran in", ray.get(where.remote(), timeout=float(os.environ["WAIT"])))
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
    result = uv_run(tmp_path, SCRIPT, ADDRESS="local", WAIT="60")
    assert "ran in" in result.stdout, result.stderr


def test_separate_cluster(store, tmp_path, other_cluster):
    result = uv_run(tmp_path, SCRIPT, ADDRESS="auto", WAIT="60")
    assert "ran in" in result.stdout, result.stderr


def test_the_users_own_setting_is_kept(store, tmp_path, no_ray):
    """Also shows that the tests above would fail without rehone's setting."""
    result = uv_run(tmp_path, SCRIPT, ADDRESS="local", WAIT="8",
                    RAY_ENABLE_UV_RUN_RUNTIME_ENV="1")
    assert "ran in" not in result.stdout
    assert "GetTimeoutError" in result.stderr or "prod.env" in result.stderr
