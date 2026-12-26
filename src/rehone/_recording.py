"""What a search leaves behind in MLflow.

Uses only `MlflowClient`, so the caller's own MLflow settings stay as they are.
"""

import json
import os
import tempfile
from contextlib import contextmanager
from importlib.metadata import version
from pathlib import Path
from threading import Lock

import numpy as np
import sklearn
from mlflow.entities import Metric, Param, RunTag
from mlflow.utils.time import get_current_time_millis
from optuna.distributions import distribution_to_json
from sklearn.pipeline import Pipeline

from rehone._seeds import json_form

FORMAT = 1  # of trials.json
NO_LINKS = "MLFLOW_SUPPRESS_PRINTING_URL_TO_STDOUT"
PROGRESS_BAR = "MLFLOW_ENABLE_ARTIFACTS_PROGRESS_BAR"
_changing_environment = Lock()


@contextmanager
def session(client, experiment_id, *, space, settings, tags, seeds=()):
    """A run for one search. Marked as failed or killed if the block raises."""
    run = client.create_run(experiment_id, tags={
        "rehone.version": version("rehone"), **tags})
    recorded = Session(client, experiment_id, run.info.run_id, space, seeds)
    try:
        client.log_batch(recorded.run_id, params=_params(settings))
        # Also shows, before any training, that files can be stored
        recorded.write_trials()
        yield recorded
        recorded.write_trials()
        _end(client, recorded.run_id, "FINISHED")
    except BaseException as error:
        interrupted = isinstance(error, KeyboardInterrupt)
        try:
            _end(client, recorded.run_id,
                 "KILLED" if interrupted else "FAILED")
            recorded.write_trials()
        except Exception:
            pass  # must not hide the first error
        raise


class Session:
    """The run of one search."""

    def __init__(self, client, experiment_id, run_id, space, seeds=()):
        self.client = client
        self.experiment_id = experiment_id
        self.run_id = run_id
        self.space = space
        self.trials = []  # in the order they ended
        # Which parent a config came from, until a trial with it has ended
        self.origins = {json_form(s.config): s.parent for s in seeds}

    def add(self, trial):
        """Record a trial that has ended."""
        self.trials.append(trial)
        steps = "unknown" if trial.steps is None else trial.steps
        tags = {"mlflow.parentRunId": self.run_id,
                "rehone.outcome": trial.outcome, "rehone.steps": steps}
        # By config, as a trial's position doesn't tell: several run at once
        parent = self.origins.pop(json_form(trial.config), None)
        if parent is not None:
            tags["rehone.parent"] = parent
        if trial.error is not None:
            tags["rehone.error"] = trial.error[-5000:]  # the error comes last
        now = get_current_time_millis()
        metrics = [Metric("score", score, now, step or 0)
                   for step, score in trial.reports]
        if trial.fold_scores is not None:
            metrics += [Metric("fold_score", score, now, fold)
                        for fold, score in enumerate(trial.fold_scores)]
            metrics.append(
                Metric("score_std", float(np.std(trial.fold_scores)), now, 0))
        run_id = self.client.create_run(self.experiment_id).info.run_id
        self.client.log_batch(
            run_id, params=_params(trial.config), metrics=metrics,
            tags=[RunTag(name, str(value)) for name, value in tags.items()])
        _end(self.client, run_id,
             "FINISHED" if trial.error is None else "FAILED")

    def add_best(self, trial):
        """Record which trial was the best."""
        self.client.log_batch(
            self.run_id,
            metrics=[Metric("best_score", trial.score,
                            get_current_time_millis(), 0)],
            params=_params({"best_params": json.dumps(trial.config)}))

    def write_trials(self):
        """Write trials.json, which later searches read."""
        self.client.log_dict(self.run_id, {
            "format": FORMAT,
            "space": {name: json.loads(distribution_to_json(distribution))
                      for name, distribution in self.space.items()},
            "trials": [{"config": t.config, "outcome": t.outcome,
                        "steps": t.steps, "score": t.score,
                        "last_score": t.last_score} for t in self.trials],
        }, "trials.json")


def add_comparison(client, run_id, result, min_gain):
    """Record what `challenger` found, in place of an earlier comparison."""
    # MLflow shows the latest value, and the clock of another machine may be behind
    earlier = client.get_metric_history(run_id, "challenger_gain")
    now = max([get_current_time_millis(), *(m.timestamp + 1 for m in earlier)])
    incumbent = result.parent_run_id or model_type(result.incumbent)
    client.log_batch(
        run_id,
        metrics=[Metric("challenger_score", result.score, now, 0),
                 Metric("incumbent_score", result.incumbent_score, now, 0),
                 Metric("challenger_gain", result.gain, now, 0)],
        tags=[RunTag("rehone.incumbent", incumbent),
              RunTag("rehone.min_gain", str(min_gain)),
              RunTag("rehone.is_better", str(result.is_better))])


def describe(estimator):
    """An estimator with all its parameters, as text."""
    with sklearn.config_context(print_changed_only=False):
        try:
            # sklearn shortens long texts by default
            return estimator.__repr__(N_CHAR_MAX=float("inf"))
        except TypeError:  # its own `__repr__`
            return repr(estimator)


def model_type(estimator):
    """The full class name; for a pipeline, that of every stage by name."""
    if isinstance(estimator, Pipeline):
        return ", ".join(f"{name}={model_type(stage)}"
                         for name, stage in estimator.steps)
    if estimator is None or isinstance(estimator, str):  # "passthrough"
        return str(estimator)
    kind = type(estimator)
    return f"{kind.__module__}.{kind.__qualname__}"


def read_trials(client, run_id):
    """The content of a session's trials.json: None if it has none, and an empty
    dict if it can't be read."""
    if "trials.json" not in {f.path for f in client.list_artifacts(run_id)}:
        return None
    with (tempfile.TemporaryDirectory() as folder,
          _environment(PROGRESS_BAR, "false")):
        path = client.download_artifacts(run_id, "trials.json", folder)
        try:
            content = json.loads(Path(path).read_text())
        except ValueError:
            content = None
    return content if isinstance(content, dict) else {}


def _end(client, run_id, status):
    # MLflow prints a link here, with the password of the address in it
    with _environment(NO_LINKS, "true"):
        client.set_terminated(run_id, status)


@contextmanager
def _environment(name, value):
    """Set a variable for a moment. One at a time, or searches in two threads
    could leave it changed."""
    with _changing_environment:
        before = os.environ.get(name)
        os.environ[name] = value
        try:
            yield
        finally:
            if before is None:
                del os.environ[name]
            else:
                os.environ[name] = before


def _params(values):
    return [Param(name, str(value)) for name, value in values.items()]
