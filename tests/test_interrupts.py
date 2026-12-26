"""Ctrl-C, sent to a script of its own."""

import os
import signal
import subprocess
import sys
import time

import pytest
from mlflow.tracking import MlflowClient

SCRIPT = """
import os, signal, sys, time
import numpy as np
from pathlib import Path
from optuna.distributions import FloatDistribution
from rehone import HoldoutSearch, RayConfig
from toys import SCRIPTED, Scripted

# Jobs that a shell starts in the background ignore Ctrl-C otherwise
signal.signal(signal.SIGINT, signal.default_int_handler)
moment = sys.argv[1]
folder = Path.cwd()

class Slow(Scripted):
    def fit(self, X, y, previous=None):
        final_fit = len(X) == 50
        if final_fit == (moment == "refit") and moment in ("trials", "refit"):
            if final_fit or self.final > 0.6:  # the others end before
                (folder / "now").touch()
                time.sleep(60)
        return super().fit(X, y, previous)

if __name__ == "__main__":
    if moment == "last record":  # while MLflow records the last trial
        from rehone._recording import Session
        add = Session.add

        def interrupted(self, trial):
            add(self, trial)
            if len(self.trials) == 4:
                (folder / "now").touch()
                time.sleep(3)  # the signal arrives here
        Session.add = interrupted
    try:
        HoldoutSearch(Slow(), {"final": FloatDistribution(0, 1)}, n_trials=4,
                      max_concurrent_trials=1 if moment == "trials" else 4,
                      steps=SCRIPTED, random_state=0, enable_pruning=False,
                      ray_config=RayConfig("local", "ray"),
                      ).fit(np.zeros((50, 2)), np.zeros(50))
        print("fit returned", flush=True)
        (folder / "now").touch()
        time.sleep(60)
    except KeyboardInterrupt:
        print("interrupted", flush=True)
"""


@pytest.mark.parametrize("moment, status, trials", [
    ("trials", "KILLED", 1), ("refit", "KILLED", 4), ("last record", "KILLED", 4),
    ("after", "FINISHED", 4)])
def test_interrupt(moment, status, trials, store, ray_folder, tmp_path):
    (tmp_path / "script.py").write_text(SCRIPT)
    process = subprocess.Popen(
        [sys.executable, "script.py", moment], stdout=subprocess.PIPE,
        stderr=subprocess.PIPE, text=True, env=dict(os.environ))
    try:
        for _ in range(400):
            if (tmp_path / "now").exists():
                break
            time.sleep(0.1)
        time.sleep(1)
        process.send_signal(signal.SIGINT)
        started = time.time()
        output, errors = process.communicate(timeout=45)
    finally:
        process.kill()
    assert time.time() - started < 30
    assert "interrupted" in output, errors
    assert ("fit returned" in output) == (moment == "after")
    runs = MlflowClient().search_runs(["0"])
    [session] = [r for r in runs if "rehone.session" in r.data.tags]
    assert session.info.status == status
    assert len(runs) == 1 + trials


TWICE = """
import os, signal, sys, threading, time
import numpy as np
from pathlib import Path
from optuna.distributions import FloatDistribution
from rehone import HoldoutSearch, RayConfig
from toys import SCRIPTED, Scripted
import ray

started = Path.cwd() / "started"  # the trial that takes long

ray.init("local", num_cpus=2, include_dashboard=False)

class Slow(Scripted):
    def fit(self, X, y, previous=None):
        # One of the two ends early, but not before the other has started
        if self.wait and self.final > 0.6:
            started.touch()
            time.sleep(self.wait)
        while self.wait and not started.exists():
            time.sleep(0.1)
        return Scripted(self.final).fit(X, y, previous)

recording_failed = threading.Event()

def broken(self, trial):
    recording_failed.set()
    raise OSError("the disk is full")

def search(wait):
    space = {"final": FloatDistribution(0, 1)}
    return HoldoutSearch(Slow(wait=wait), space, n_trials=2, steps=SCRIPTED,
                         random_state=0,
                         enable_pruning=False, ray_config=RayConfig(None, "ray")
                         ).fit(np.zeros((50, 2)), np.zeros(50))

def press_twice():
    while not started.exists():
        time.sleep(0.1)
    if sys.argv[1] == "mlflow error":
        recording_failed.wait()
    # Python merges two signals that arrive while Ray blocks, for up to 1 s
    for wait in (1, 1.5):
        time.sleep(wait)
        os.kill(os.getpid(), signal.SIGINT)

from rehone import _locations
_locations.connect(RayConfig())
from rehone._recording import Session
add = Session.add
if sys.argv[1] == "mlflow error":
    Session.add = broken
threading.Thread(target=press_twice).start()
try:
    search(60)
except KeyboardInterrupt as error:
    kept = error  # as a notebook does
    print("interrupted", flush=True)
Session.add = add
search(0)
print("searched again", flush=True)
"""


@pytest.mark.parametrize("before", ["nothing", "mlflow error"])
def test_searching_again_after_a_second_interrupt(before, store, ray_folder,
                                                  tmp_path):
    (tmp_path / "script.py").write_text(TWICE)
    result = subprocess.run([sys.executable, "script.py", before], timeout=50,
                            capture_output=True, text=True)
    assert "interrupted" in result.stdout, result.stderr
    assert "searched again" in result.stdout, result.stderr
