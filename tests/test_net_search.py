"""Whole searches over skorch nets on Ray."""

import pickle
import subprocess
import sys
import warnings
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from mlflow.tracking import MlflowClient
from optuna.distributions import FloatDistribution as Float
from optuna.distributions import IntDistribution as Int
from sklearn.exceptions import FitFailedWarning
from sklearn.linear_model import SGDClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from rehone import (
    CVSearch, HoldoutSearch, MLflowConfig, RayConfig, StepTrainingWarning,
)
from rehone._skorch import Epochs

pytest.importorskip("skorch")
from skorch.callbacks import Checkpoint, EarlyStopping
from skorch.dataset import ValidSplit
from skorch.helper import predefined_split
from toy_nets import KeepBest, Net, OwnFit, epochs, net

RNG = np.random.default_rng(0)
X = RNG.normal(size=(300, 10)).astype(np.float32)
Y = (X[:, 0] - X[:, 1] + RNG.normal(size=300) > 0).astype(np.int64)
RATES = {"lr": Float(0.001, 1, log=True)}

BOTH = pytest.mark.parametrize("kind", [HoldoutSearch, CVSearch])


def fit(kind, estimator, space=RATES, X=X, y=Y, **options):
    defaults = {"n_trials": 3, "random_state": 0,
                "ray_config": RayConfig(storage_path="ray"),
                "mlflow_config": MLflowConfig(experiment_name="nets")}
    return kind(estimator, space, **{**defaults, **options}).fit(X, y)


def nothing_recorded():
    return MlflowClient().get_experiment_by_name("nets") is None


@pytest.fixture
def tasks(ray_cluster, monkeypatch):
    """The names of the Ray tasks that searches start next to their trials."""
    from rehone import _trials

    names, run = [], _trials._run_task

    def noted(work, *arguments):
        names.append(work.__name__)
        return run(work, *arguments)

    monkeypatch.setattr(_trials, "_run_task", noted)
    return names


# Sending a net back

MODULE = """
import torch
from torch import nn

class Net(nn.Module):
    def __init__(self, width=4):
        super().__init__()
        self.layers = nn.Sequential(
            nn.Linear(10, width), nn.Linear(width, 2), nn.Softmax(dim=-1))

    def forward(self, X):
        return self.layers(X)
"""
SCRIPT = """
import pickle
import sys
import numpy as np
from optuna.distributions import FloatDistribution
from rehone import CVSearch, HoldoutSearch, MLflowConfig, RayConfig
from skorch import NeuralNetClassifier

kind, fitted = sys.argv[1:]
X = np.random.default_rng(0).normal(size=(60, 10)).astype("float32")
y = (X[:, 0] > 0).astype("int64")
net = NeuralNetClassifier(Net, max_epochs=3, train_split=None, verbose=0)
if fitted == "fitted":
    net.fit(X, y)
search = {"CVSearch": CVSearch, "HoldoutSearch": HoldoutSearch}[kind](
    net, {"lr": FloatDistribution(0.01, 0.1)}, n_trials=2,
    mlflow_config=MLflowConfig(experiment_name="nets"),
    ray_config=RayConfig(storage_path="ray")).fit(X, y)
for one in (search, search.best_estimator_):
    pickle.loads(pickle.dumps(one))
print("DONE", len(search.best_estimator_.history))
"""


def run_script(folder, script, *arguments):
    folder.mkdir()
    (folder / "my_net.py").write_text(MODULE)
    (folder / "train.py").write_text(script)
    return subprocess.run(
        [sys.executable, str(folder / "train.py"), *arguments],
        capture_output=True, text=True, timeout=100)


@pytest.mark.parametrize("kind, fitted", [
    ("HoldoutSearch", "new"), ("HoldoutSearch", "fitted"), ("CVSearch", "new")])
def test_module_in_the_script(kind, fitted, store, no_ray, tmp_path):
    result = run_script(tmp_path / "code", MODULE + SCRIPT, kind, fitted)
    assert result.returncode == 1
    last = result.stderr[result.stderr.rindex("RuntimeError:"):]
    assert "can't be sent back" in last and "Can't pickle" in last
    assert "file that can be imported" in last
    assert "Experiment:" not in result.stdout  # printed before any trial
    assert nothing_recorded()
    assert MlflowClient().search_runs(["0"]) == []


@pytest.mark.parametrize("fitted", ["new", "fitted"])
def test_module_in_a_file(fitted, store, no_ray, tmp_path):
    result = run_script(tmp_path / "code", "from my_net import Net\n" + SCRIPT,
                        "HoldoutSearch", fitted)
    assert "DONE 3" in result.stdout, result.stderr[-3000:]


@BOTH
def test_versions_that_do_not_fit_together(kind, ray_cluster, store,
                                           monkeypatch):
    """As with torch 2.16, which this process can't load a net with."""
    from rehone import _trials

    def refuse(text):
        raise pickle.UnpicklingError("Weights only load failed")

    monkeypatch.setattr(_trials, "cloudpickle", SimpleNamespace(
        loads=refuse, dumps=_trials.cloudpickle.dumps))
    pipeline = make_pipeline(StandardScaler(), net())
    with pytest.raises(RuntimeError, match="(?s)UnpicklingError: Weights only "
                       "load failed.*torch_load_kwargs"):
        fit(kind, pipeline, {"neuralnetclassifier__lr": Float(0.01, 0.1)})
    assert nothing_recorded()


def test_other_ray_errors_are_not_blamed_on_the_net(ray_cluster, monkeypatch):
    from rehone import _trials

    def lost(*arguments):
        raise ray_cluster.exceptions.WorkerCrashedError

    monkeypatch.setattr(_trials, "_run_task", lost)
    with pytest.raises(ray_cluster.exceptions.WorkerCrashedError):
        _trials.check_net(None, {}, {})


def test_lowest_values_that_cannot_be_built(tasks, store):
    with pytest.warns(FitFailedWarning, match="no width"):
        search = fit(HoldoutSearch, net(), {"module__width": Int(0, 1)},
                     n_trials=8)
    widths = [c["module__width"] for c in search.cv_results_["params"]]
    failed = list(search.cv_results_["outcome"] == "failed")
    assert failed == [width == 0 for width in widths]
    assert tasks == ["_untrained_net", "_refit"]


def test_which_searches_send_a_net_first(tasks, store):
    fit(HoldoutSearch, SGDClassifier(), {"alpha": Float(0.01, 1)}, n_trials=1)
    assert tasks == ["_refit"]
    # A user's own adapter may return another kind of model
    fit(HoldoutSearch, net(), n_trials=1, steps=Epochs())
    assert tasks == ["_refit"] * 2
    with pytest.warns(StepTrainingWarning, match="can't train in steps"):
        fit(HoldoutSearch, OwnFit(Net, max_epochs=2, train_split=None,
                                  verbose=0), n_trials=1)
    assert tasks[2:] == ["_untrained_net", "_refit"]


# Searching

@pytest.mark.usefixtures("ray_cluster", "store")
def test_poor_nets_are_pruned():
    pipeline = make_pipeline(StandardScaler(), net(max_epochs=30))
    search = fit(HoldoutSearch, pipeline, {
        f"neuralnetclassifier__{name}": d for name, d in RATES.items()},
        n_trials=12, grace_period=3, scoring="neg_log_loss")
    outcomes, steps = (search.cv_results_[name] for name in ("outcome", "steps"))
    assert set(outcomes) == {"completed", "pruned"}
    assert set(steps[outcomes == "pruned"]) <= {3, 9, 27}
    assert set(steps[outcomes == "completed"]) == {30}
    assert epochs(search.best_estimator_[-1]) == 30
    for one in (search, search.best_estimator_):
        restored = pickle.loads(pickle.dumps(one))
        restored = getattr(restored, "best_estimator_", restored)
        assert (restored.predict(X) == search.best_estimator_.predict(X)).all()


@pytest.mark.usefixtures("ray_cluster", "store")
@pytest.mark.parametrize("pruning", [True, False])
def test_longer_than_max_iter(pruning):
    with pytest.warns(StepTrainingWarning, match="max_iter=6") as caught:
        search = fit(HoldoutSearch, net(), max_iter=6, enable_pruning=pruning)
    assert sum(w.category is StepTrainingWarning for w in caught) == 1
    assert set(search.cv_results_["steps"]) == {6}
    assert epochs(search.best_estimator_) == 6
    assert search.best_estimator_.max_epochs == 6


def lowest_rate(model, X, y):
    return -model.lr


def highest_rate(model, X, y):
    return model.lr


def test_chain(tasks, store):
    """Fresh, warm, and a greedy search that finds another best config than its
    first parent's."""
    fresh = fit(HoldoutSearch, net(), enable_pruning=False)
    warm = fit(HoldoutSearch, net(), mode="warm", parents=[fresh.run_id_],
               n_seeds=2, n_trials=4, enable_pruning=False)
    assert fresh.best_params_ in warm.cv_results_["params"]
    greedy = fit(HoldoutSearch, net(), mode="greedy", scoring=lowest_rate,
                 parents=[warm.run_id_, fresh.run_id_], n_seeds=4)
    assert set(greedy.cv_results_["steps"]) == {12}
    assert greedy.best_params_ != warm.best_params_
    del tasks[:]
    result = greedy.challenger(X, Y)
    assert tasks == ["_refit"]  # it has been sent back before
    assert result.incumbent.lr == warm.best_params_["lr"]
    assert epochs(result.incumbent) == epochs(result.estimator) == 12


def fewest_epochs(model, X, y):
    return -epochs(model)


@pytest.mark.usefixtures("ray_cluster", "store")
@pytest.mark.parametrize("stops", [True, False])
def test_cross_validated(stops):
    callbacks = [EarlyStopping(monitor="train_loss", patience=2,
                               threshold=0.9)] if stops else None
    with warnings.catch_warnings():
        warnings.simplefilter("error", StepTrainingWarning)
        search = fit(CVSearch, net(callbacks=callbacks), cv=3,
                     scoring=fewest_epochs)
    scores = [search.cv_results_[f"split{i}_test_score"] for i in range(3)]
    assert np.all(np.array(scores) == (-3 if stops else -12))
    assert epochs(search.best_estimator_) == (3 if stops else 12)
    # Nothing that Ray does to this process gets in the way of a second search,
    # or of a pickle
    fit(CVSearch, search.estimator, cv=3, n_trials=1)
    pickle.loads(pickle.dumps(search))


@pytest.mark.usefixtures("ray_cluster", "store")
@BOTH
def test_rows_held_back(kind):
    default = net(train_split=ValidSplit(5, stratified=True))
    with pytest.warns(StepTrainingWarning, match="train_split=None") as caught:
        search = fit(kind, default)
    assert sum(w.category is StepTrainingWarning for w in caught) == 1
    assert "valid_loss" in search.best_estimator_.history[-1]


@BOTH
@pytest.mark.parametrize("split", ["none", "own"])
def test_nothing_held_back(kind, split):
    from skorch.dataset import Dataset

    model = net(train_split=None if split == "none" else predefined_split(
        Dataset(X[:50], Y[:50])))
    search = kind(model, RATES)
    assert search._check_model({"lr": 0.1}, X, Y, search._training()[0]) == []


@BOTH
def test_rows_held_back_by_a_net_with_its_own_fit(kind):
    search = kind(make_pipeline(OwnFit(Net)), {"ownfit__lr": Float(0, 1)})
    messages = search._check_model({"ownfit__lr": 0.1}, X, Y,
                                   search._training()[0])
    assert "OwnFit holds back" in messages[0]


def test_early_stopping_is_an_error_before_ray(store, monkeypatch):
    from rehone import _locations

    def refuse(config):
        raise AssertionError("Ray was started")

    monkeypatch.setattr(_locations, "connect", refuse)
    with pytest.raises(ValueError, match="EarlyStopping"):
        fit(HoldoutSearch, net(callbacks=[("es", EarlyStopping())]))


# Files that a net writes

def test_files_of_the_final_fit(store, no_ray, tmp_path):
    """Ray starts in this folder, as it does for a user."""
    names = ["params.pt", "optimizer.pt", "criterion.pt", "history.json"]
    for name in names:
        Path(name).write_text("mine")
    model = net(lr=1.5, callbacks=[Checkpoint(load_best=True)],
                train_split=ValidSplit(5, stratified=True))
    space = {"lr": Float(1, 2)}
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", StepTrainingWarning)
        parent = fit(HoldoutSearch, model, space, enable_pruning=False,
                     scoring=highest_rate)
        search = fit(HoldoutSearch, model, space, mode="greedy",
                     parents=[parent.run_id_], scoring=lowest_rate)
    before = set(tmp_path.iterdir())
    result = search.challenger(X, Y)
    assert result.incumbent is not result.estimator
    assert set(tmp_path.iterdir()) == before
    assert {p.name for p in before} <= {*names, "ray", "mlflow.db", "mlruns",
                                        "mlartifacts"}
    assert all(Path(name).read_text() == "mine" for name in names)
    # The best epoch was loaded from the temporary folder
    history = result.estimator.history
    assert history[-1, "valid_loss_best"] and len(history) < 12


def kept_best(model, X, y):
    callback = dict(model.callbacks_)["KeepBest"]
    if not hasattr(callback, "own_"):  # before full length
        return 0.5
    return float(callback.own_ and callback.changed_)


@pytest.mark.usefixtures("ray_cluster", "store")
@pytest.mark.filterwarnings("ignore::rehone.StepTrainingWarning")
def test_files_of_trials_at_once():
    model = net(callbacks=[KeepBest(wait=0.05)],
                train_split=ValidSplit(5, stratified=True))
    search = fit(HoldoutSearch, model, {"lr": Float(1, 2)}, n_trials=6,
                 max_concurrent_trials=2, scoring=kept_best,
                 enable_pruning=False)
    assert list(search.cv_results_["mean_test_score"]) == [1] * 6


def test_the_worker_goes_back_to_its_folder(tmp_path, monkeypatch):
    import os

    from rehone import _trials

    monkeypatch.chdir(tmp_path)

    def work(fetch, config):
        Path("file").write_text("")
        raise ValueError(os.getcwd())

    with pytest.raises(ValueError) as caught:
        _trials._in_temporary_folder(work, None, None)
    assert Path.cwd() == tmp_path and list(tmp_path.iterdir()) == []
    assert not Path(str(caught.value)).exists()
