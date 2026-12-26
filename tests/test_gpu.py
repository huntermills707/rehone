"""Models that train on a GPU. Skipped without one, so run these by hand on a
computer that has two: see docs/openspec-brief.md."""

import json
import os
import subprocess
import sys

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("skorch")
pytest.importorskip("xgboost")

pytestmark = [
    pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU"),
    pytest.mark.filterwarnings("ignore"),
]
TWO = pytest.mark.skipif(torch.cuda.device_count() < 2, reason="needs 2 GPUs")
LIBRARY = pytest.mark.parametrize("library", ["skorch", "xgboost"])

# The caller sees no GPU, as a laptop that uses a cluster with some
SCRIPT = """
import json
import os
import sys
library, share, trials = sys.argv[1], float(sys.argv[2]), int(sys.argv[3])

import numpy as np
from gpu_models import GpuBooster, GpuNet, uses
from optuna.distributions import FloatDistribution
from rehone import HoldoutSearch, RayConfig
from toy_nets import Net

assert os.environ["CUDA_VISIBLE_DEVICES"] == ""
X = np.random.default_rng(0).normal(size=(400, 10)).astype("float32")
y = (X[:, 0] > 0).astype("int64")
if library == "skorch":
    model = GpuNet(Net, max_epochs=12, train_split=None, verbose=0,
                   device="cuda")
    space = {"lr": FloatDistribution(0.01, 0.1)}
else:
    model = GpuBooster(n_estimators=12, device="cuda")
    space = {"learning_rate": FloatDistribution(0.01, 0.1)}

def highest(model, X, y):
    return next(getattr(model, name) for name in space)

def lowest(model, X, y):
    return -highest(model, X, y)

options = dict(resources_per_trial={"cpu": 1, "gpu": share}, n_trials=trials,
               max_concurrent_trials=2, enable_pruning=False,
               ray_config=RayConfig("auto", os.path.abspath("ray")))
first = HoldoutSearch(model, space, scoring=highest, **options).fit(X, y)
trained = uses()
search = HoldoutSearch(model, space, scoring=lowest, mode="greedy", n_seeds=2,
                       parents=[first.run_id_], **options).fit(X, y)
before = len(uses())
result = search.challenger(X, y)
assert result.incumbent is not result.estimator
for fitted in (result.estimator, result.incumbent):
    assert fitted.predict(X).shape == (400,)
print("RESULT", json.dumps({
    "trials": trained[:-1], "refit": trained[-1],
    "incumbent": uses()[before:],
    "outcomes": list(first.cv_results_["outcome"])}))
"""


@pytest.fixture
def gpu_cluster(ray_folder, monkeypatch, tmp_path, request):
    """The cluster finds the GPUs itself. The caller is told of none."""
    monkeypatch.setenv("GPU_NOTES", str(tmp_path / "notes"))
    return request.getfixturevalue("other_cluster")


def search(library, share, trials, tmp_path):
    (tmp_path / "train.py").write_text(SCRIPT)
    result = subprocess.run(
        [sys.executable, "train.py", library, str(share), str(trials)],
        capture_output=True, text=True, timeout=200, cwd=tmp_path,
        env={**os.environ, "CUDA_VISIBLE_DEVICES": ""})
    assert result.returncode == 0, result.stdout[-2000:] + result.stderr[-3000:]
    [line] = [line for line in result.stdout.splitlines()
              if line.startswith("RESULT")]
    found = json.loads(line.split(" ", 1)[1])
    assert found["outcomes"] == ["completed"] * trials
    assert len(found["trials"]) == trials and len(found["incumbent"]) == 1
    for use in (*found["trials"], found["refit"], *found["incumbent"]):
        assert use["trained_on"] == "cuda"
        assert len(use["visible"].split(",")) == 1 and use["visible"] != ""
    return found


def overlapping(uses):
    """Pairs of trainings that ran at the same time."""
    return [(a, b) for i, a in enumerate(uses) for b in uses[i + 1:]
            if a["start"] < b["end"] and b["start"] < a["end"]]


@TWO
@LIBRARY
def test_one_gpu_per_trial(library, store, gpu_cluster, tmp_path):
    found = search(library, 1, 6, tmp_path)
    at_once = overlapping(found["trials"])
    assert at_once
    assert all(a["visible"] != b["visible"] for a, b in at_once)


@LIBRARY
def test_trials_that_share_a_gpu(library, store, monkeypatch, tmp_path,
                                 request):
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "0")  # for the cluster
    request.getfixturevalue("gpu_cluster")
    found = search(library, 0.5, 6, tmp_path)
    assert {use["visible"] for use in found["trials"]} == {"0"}
    assert overlapping(found["trials"])


def test_documented_example(store, no_ray, regression, monkeypatch, tmp_path):
    from optuna.distributions import IntDistribution
    from test_docs import example
    from xgboost import XGBClassifier

    from rehone import HoldoutSearch

    monkeypatch.setenv("RAY_STORAGE", str(tmp_path / "ray"))
    X, y = regression
    names = {"HoldoutSearch": HoldoutSearch, "XGBClassifier": XGBClassifier,
             "space": {"max_depth": IntDistribution(2, 5)},
             "X": X, "y": (y > 0).astype(int)}
    code = example("GPU trials").replace("HoldoutSearch(", "search = "
                                         "HoldoutSearch(n_trials=3, estimator=", 1)
    exec(code.replace("space,", "param_distributions=space,"), names)
    search = names["search"]
    assert set(search.cv_results_["outcome"]) <= {"completed", "pruned"}
    assert '"device":"cuda' in search.best_estimator_.get_booster(
        ).save_config()
