"""Running trials on Ray, with configs from Optuna.

Imported only once `_locations.connect` has prepared Ray.
"""

import copy
import gc
import math
import os
import signal
import threading
import warnings
from contextlib import contextmanager
from dataclasses import dataclass, field
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any

import numpy as np
import ray
from optuna.samplers import TPESampler
from ray import cloudpickle, tune
from ray.tune.schedulers import ASHAScheduler
from ray.tune.search.optuna import OptunaSearch
from sklearn.base import clone
from sklearn.utils import _safe_indexing
from sklearn.utils.metaestimators import _safe_split
from sklearn.utils.validation import _num_samples

from rehone._steps import StepTrainingWarning, last_stage, train_steps

COMPLETED, PRUNED, FAILED = "completed", "pruned", "failed"


@dataclass(frozen=True)
class Task:
    """What every trial of a search shares."""

    estimator: Any
    X: Any
    y: Any
    splits: list  # pairs of row positions: for training, for validation
    scorer: Any
    options: dict | None  # for `train_steps`; None for a plain `fit`
    resources: dict  # for one trial, with Ray Tune's names


@dataclass
class TrialRecord:
    """What one trial did."""

    config: dict
    reports: list = field(default_factory=list)  # (step or None, score)
    complete: bool = False  # trained to full length
    outcome: str | None = None  # None until the trial ends
    error: str | None = None  # the traceback of a failed trial
    fold_scores: list | None = None  # of a completed cross-validated trial

    @property
    def steps(self):
        return self.reports[-1][0] if self.reports else None

    @property
    def last_score(self):
        return self.reports[-1][1] if self.reports else None

    @property
    def score(self):
        return self.last_score if self.outcome == COMPLETED else None


def _select(data, rows):
    """A copy of some rows. ``y`` may be None, as for clustering."""
    return None if data is None else _own(_safe_indexing(data, rows))


def _own(selected):
    """The selected rows, which a pipeline's stage may edit. Those of a list or
    an array of objects are still the caller's until copied."""
    shared = isinstance(selected, list) or (
        getattr(selected, "dtype", None) == object)
    return copy.deepcopy(selected) if shared else selected


def configure(task, config):
    """The estimator with a config, and the names of its unset `n_jobs`.

    Those get the CPUs a trial reserves: for some libraries, unset means every
    core of the machine.
    """
    model = clone(task.estimator).set_params(**config)
    unset = [name for name, value in model.get_params().items()
             if name.split("__")[-1] == "n_jobs" and value is None]
    cpus = max(1, int(task.resources.get("cpu", 0)))
    return model.set_params(**dict.fromkeys(unset, cpus)), unset


def run_trial(task, config, report):
    """Train one config, and report its score at every checkpoint.

    With a plain `fit`, train it on every fold, and report the mean.
    """
    model, _ = configure(task, config)
    if task.options is None:
        scores = _score_folds(task, model)
        report({"score": float(np.mean(scores)), "fold_scores": scores,
                "complete": True, "warnings": []})
        return
    [(training, validation)] = task.splits
    X, y = (_select(data, training) for data in (task.X, task.y))
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        checkpoints = train_steps(model, X, y, **task.options)
    # The process that called `fit` gives them, once per search
    messages = [str(w.message) for w in caught
                if issubclass(w.category, StepTrainingWarning)]
    for checkpoint in checkpoints:
        # A fresh copy each time, as a pipeline's stage may edit its input
        held_out = [_select(data, validation) for data in (task.X, task.y)]
        score = _score(task, checkpoint.estimator, held_out)
        result = {"score": score, "complete": checkpoint.complete,
                  "warnings": messages}
        if checkpoint.step is not None:  # Ray can't compare None
            result["step"] = int(checkpoint.step)  # JSON has no NumPy
        report(result)
        messages = []


def _score_folds(task, model):
    """The score of a new copy of the model on every fold."""
    scores = []
    for number, (training, validation) in enumerate(task.splits):
        fold = clone(model)
        # Selects the columns of a precomputed kernel too
        fold.fit(*map(_own, _safe_split(fold, task.X, task.y, training)))
        held_out = map(_own, _safe_split(fold, task.X, task.y, validation,
                                         training))
        scores.append(_score(task, fold, held_out, f" of fold {number}"))
    return scores


def _score(task, fitted, held_out, where=""):
    score = float(task.scorer(fitted, *held_out))
    if math.isnan(score):
        raise ValueError(f"The validation score{where} is not a number")
    return score


class _Holder:
    """Owns the task, so that Ray frees its memory when this actor ends.

    Ray keeps what `tune.with_parameters` or `ray.put` store for as long as the
    calling process lives.
    """

    def __init__(self, task):
        self.reference = ray.put(task)

    def get(self):
        # In a list, or Ray would copy the task for every trial
        return [self.reference]


@contextmanager
def held(task):
    """Share a task with trials. Gives a function that fetches it."""
    holder = ray.remote(num_cpus=0)(_Holder).remote(task)
    try:
        # Fails here if a worker can't load it, not in every trial
        ray.get(holder.get.remote())
        yield lambda: ray.get(ray.get(holder.get.remote())[0])
    finally:
        ray.kill(holder)


class _Collector(tune.Callback):
    """Follows the trials in the process that called `fit`.

    Ray swallows an error raised here, so the first one is kept.
    """

    def __init__(self, on_end=None):
        self.trials = {}
        self.messages = []  # texts of `StepTrainingWarning`s
        self.on_end = on_end
        self.error = None
        self.interrupted = False

    def __reduce__(self):
        # Ray saves its callbacks at the storage path, which others may read,
        # and `on_end` may know a password
        return _Collector, ()

    def setup(self, **info):
        # Replaces Ray's handler for Ctrl-C, set just before: Ray doesn't tell
        # whether it was used
        if threading.current_thread() is threading.main_thread():
            signal.signal(signal.SIGINT, self._interrupt)

    def _interrupt(self, number, frame):
        self.interrupted = True
        # A second Ctrl-C doesn't wait for Ray to stop the trials
        signal.signal(signal.SIGINT, signal.default_int_handler)

    def on_trial_start(self, iteration, trials, trial, **info):
        self.trials[trial.trial_id] = TrialRecord(dict(trial.config))

    def on_trial_result(self, iteration, trials, trial, result, **info):
        record = self.trials[trial.trial_id]
        record.reports.append((result.get("step"), result["score"]))
        self.messages += result["warnings"]
        record.complete = result["complete"]
        record.fold_scores = result.get("fold_scores")

    def on_trial_complete(self, iteration, trials, trial, **info):
        record = self.trials[trial.trial_id]
        # Ray may stop a trial on its last report; that one is still complete
        record.outcome = COMPLETED if record.complete else PRUNED
        self._end(record)

    def on_trial_error(self, iteration, trials, trial, **info):
        record = self.trials.setdefault(
            trial.trial_id, TrialRecord(dict(trial.config)))
        record.outcome = FAILED
        record.fold_scores = None
        try:
            record.error = Path(trial.error_file).read_text()
        except (OSError, TypeError):  # no file
            record.error = "Unknown error"
        self._end(record)

    def _end(self, record):
        if self.error is None and self.on_end is not None:
            try:
                self.on_end(record)
            except Exception as error:
                self.error = error


class _StopEarly(tune.Stopper):
    """Ends the run after an error in the collector, or Ctrl-C."""

    def __init__(self, collector):
        self.collector = collector

    def __call__(self, trial_id, result):
        return False

    def stop_all(self):
        return self.collector.error is not None or self.collector.interrupted


def run_trials(fetch, space, resources, *, n_trials, n_startup_trials, seed,
               max_concurrent_trials, pruning, storage_path, name, on_end,
               first_configs=(), verbose=0):
    """Run all trials. Returns their records, and the warnings they gave.

    ``first_configs`` are tried before any that Optuna chooses.
    ``pruning`` holds arguments for `ASHAScheduler`, or is None. ``verbose`` is
    Ray's, which needs an `int` rather than NumPy's. ``on_end`` is
    called with every record as its trial ends; if it raises, the search stops
    and the error is raised.
    """
    def trial(config):
        run_trial(fetch(), config, tune.report)

    # Ray's default counts trials that are still running as random ones
    sampler = TPESampler(n_startup_trials=n_startup_trials, seed=seed,
                         constant_liar=False)
    collector = _Collector(on_end)
    tuner = tune.Tuner(
        tune.with_resources(trial, resources),
        tune_config=tune.TuneConfig(
            metric="score", mode="max", num_samples=n_trials,
            search_alg=OptunaSearch(space, metric="score", mode="max",
                                    sampler=sampler,
                                    points_to_evaluate=list(first_configs)),
            scheduler=pruning and ASHAScheduler(time_attr="step", **pruning),
            max_concurrent_trials=max_concurrent_trials, reuse_actors=True),
        run_config=tune.RunConfig(
            name=name, storage_path=storage_path, callbacks=[collector],
            stop=_StopEarly(collector), verbose=verbose))
    with _own_interrupt_handler():
        try:
            tuner.fit()
        except KeyboardInterrupt:  # a second Ctrl-C
            collector.interrupted = True
            collector.error = None  # its traceback holds Ray's run
    if collector.interrupted:
        # What is left of Ray's run holds the trials' CPUs, in a cycle. The next
        # search would wait for them forever
        gc.collect()
    if collector.error is not None:
        raise collector.error
    records = list(collector.trials.values())
    ended = sum(r.outcome is not None for r in records)
    if collector.interrupted or ended < n_trials:
        raise KeyboardInterrupt  # Ray returns as if it had finished
    return records, collector.messages


@contextmanager
def _own_interrupt_handler():
    """Put the caller's handler for Ctrl-C back after a run."""
    if threading.current_thread() is not threading.main_thread():
        yield  # Python allows no handlers here, and Ray sets none
        return
    handler = signal.getsignal(signal.SIGINT)
    try:
        yield
    finally:
        signal.signal(signal.SIGINT, handler)


def refit(fetch, config, resources):
    """Train a config on all rows, as a Ray task with a trial's resources."""
    return _run_task(_refit, fetch, config, resources)


def check_net(fetch, config, resources):
    """Raise if a net with this config can't come back from a Ray process."""
    try:
        with warnings.catch_warnings():
            # Such as skorch's that there is no GPU here
            warnings.simplefilter("ignore")
            _run_task(_untrained_net, fetch, config, resources)
    except Exception as error:
        if isinstance(error, ray.exceptions.RayError) and not isinstance(
                error, ray.exceptions.RayTaskError):
            raise  # Ray's own trouble
        cause = getattr(error, "cause", None) or error
        raise RuntimeError(
            "The net can't be sent back from Ray's processes: "
            f"{type(cause).__name__}: {cause}\nIts classes, such as the module, "
            "must be in a file that can be imported, not in the script or "
            "notebook that calls `fit`. If torch refuses to load what skorch "
            "has saved, as version 2.16 does, set torch_load_kwargs="
            "{'weights_only': False} on the net") from error


def _run_task(work, fetch, config, resources):
    """What ``work`` returns pickled, from a Ray task with a trial's
    resources."""
    amounts = dict(resources)
    task = ray.remote(_in_temporary_folder).options(
        num_cpus=amounts.pop("cpu", 0), num_gpus=amounts.pop("gpu", 0),
        memory=amounts.pop("memory", None), resources=amounts)
    reference = task.remote(work, fetch, config)
    try:
        # Pickled by hand: arrays that Ray returns are read-only, and take up
        # its memory for as long as they are used
        return cloudpickle.loads(ray.get(reference))
    except KeyboardInterrupt:
        ray.cancel(reference, force=True)
        raise


def _in_temporary_folder(work, fetch, config):
    """Keeps files that a model writes out of the user's folder. Trials have
    folders of their own."""
    before = os.getcwd()
    with TemporaryDirectory(prefix="rehone-") as folder:
        os.chdir(folder)
        try:
            return work(fetch, config)
        finally:
            os.chdir(before)  # Ray uses the process again


def _untrained_net(fetch, config):
    net = last_stage(configure(fetch(), config)[0])
    try:
        net.initialize()
    except Exception:
        net = None  # the trials report such errors, one by one
    return cloudpickle.dumps(net)


def _refit(fetch, config):
    task = fetch()
    model, unset = configure(task, config)
    # Selecting rows copies them, so a stage may edit its input
    rows = np.arange(_num_samples(task.X))
    X, y = (_select(data, rows) for data in (task.X, task.y))
    if task.options is None:
        model.fit(X, y)
        fitted = model  # `fit` may return nothing
    else:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", StepTrainingWarning)
            *_, last = train_steps(model, X, y, **task.options)
        fitted = last.estimator
    # A user's own adapter may return another kind of model
    if unset and hasattr(fitted, "get_params"):
        unset = fitted.get_params().keys() & unset
        fitted.set_params(**dict.fromkeys(unset))
    return cloudpickle.dumps(fitted)
