"""The scripts in examples/, run as a user runs them."""

import os
import re
import subprocess
import sys
import tempfile
from pathlib import Path

import pytest

EXAMPLES = Path(__file__).resolve().parents[1] / "examples"


@pytest.fixture
def run(tmp_path):
    """Runs a script in an empty folder, and returns what it prints."""
    # Not what the other tests set, such as the path to the made-up models
    settings = {name: value for name, value in os.environ.items()
                if not name.startswith(("RAY_", "MLFLOW_", "PYTHONPATH"))}
    # Socket paths must stay short
    with tempfile.TemporaryDirectory(prefix="rehone-", dir="/tmp",
                                     ignore_cleanup_errors=True) as ray_folder:
        settings |= {"RAY_STORAGE": str(tmp_path / "ray"),
                     "RAY_TMPDIR": ray_folder,
                     "RAY_OVERRIDE_RESOURCES": '{"CPU":2}'}
        folder = tmp_path / "empty"
        folder.mkdir()

        def run(name):
            result = subprocess.run(
                [sys.executable, EXAMPLES / name], cwd=folder, env=settings,
                capture_output=True, text=True, timeout=300)
            assert result.returncode == 0, result.stderr
            return result.stdout

        yield run


def test_monthly_retraining(run):
    pytest.importorskip("lightgbm")
    output = run("monthly_retraining.py")
    retrained = re.findall(r"^  \d\.\d+  \{'learning_rate'", output, re.M)
    assert len(retrained) == 3
    assert "\nTo deploy: the " in output


def test_small_data(run):
    spread = re.search(r"spread between folds: (\S+)", run("small_data.py"))
    assert float(spread[1]) > 0


def test_neural_net(run):
    pytest.importorskip("skorch")
    trials = re.findall(r"^ +(\d+)  (completed|pruned) +\{'lr'",
                        run("neural_net.py"), re.M)
    assert len(trials) == 12
    assert ("30", "completed") in trials
    assert any(outcome == "pruned" for _, outcome in trials)


def test_your_own_library(run):
    output = run("your_own_library.py")
    assert "predictions_match=True" in output
    assert "steps_match=True" in output
    rounds = re.search(r"in each trial: (.+)", output)[1].split()
    assert len(rounds) == 12
    assert min(map(int, rounds)) < 60  # some were stopped early
    assert "\nR² on the rows held back: 0." in output


def test_every_script_has_a_page_and_a_test():
    scripts = {path.stem for path in EXAMPLES.glob("*.py")} - {"my_nets"}
    pages = EXAMPLES.parent / "docs/quickstarts"
    assert {page.stem for page in pages.glob("*.md")} == scripts
    for script in scripts:
        assert (f"```{{literalinclude}} ../../examples/{script}.py\n"
                in (pages / f"{script}.md").read_text())
        assert f'run("{script}.py")' in Path(__file__).read_text()
