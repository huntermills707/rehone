"""What a search leaves behind in MLflow.

Uses only `MlflowClient`, so the caller's own MLflow settings stay as they are.
"""

import json
import os
from contextlib import contextmanager
from importlib.metadata import version
from threading import Lock

import sklearn
from mlflow.entities import Metric, Param, RunTag
from mlflow.utils.time import get_current_time_millis
from optuna.distributions import distribution_to_json
from sklearn.pipeline import Pipeline

FORMAT = 1  # of trials.json
NO_LINKS = "MLFLOW_SUPPRESS_PRINTING_URL_TO_STDOUT"
_changing_environment = Lock()


@contextmanager
def session(client, experiment_id, *, space, settings, tags):
    """A run for one search. Marked as failed or killed if the block raises."""
    run = client.create_run(experiment_id, tags={
        "rehone.version": version("rehone"), **tags})
    recorded = Session(client, experiment_id, run.info.run_id, space)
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

    def __init__(self, client, experiment_id, run_id, space):
        self.client = client
        self.experiment_id = experiment_id
        self.run_id = run_id
        self.space = space
        self.trials = []  # in the order they ended

    def add(self, trial):
        """Record a trial that has ended."""
        self.trials.append(trial)
        steps = "unknown" if trial.steps is None else trial.steps
        tags = {"mlflow.parentRunId": self.run_id,
                "rehone.outcome": trial.outcome, "rehone.steps": steps}
        if trial.error is not None:
            tags["rehone.error"] = trial.error[-5000:]  # the error comes last
        now = get_current_time_millis()
        run_id = self.client.create_run(self.experiment_id).info.run_id
        self.client.log_batch(
            run_id, params=_params(trial.config),
            metrics=[Metric("score", score, now, step or 0)
                     for step, score in trial.reports],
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


def _end(client, run_id, status):
    # MLflow prints a link here, with the password of the address in it. One at a
    # time, or searches in two threads could leave the variable changed
    with _changing_environment:
        before = os.environ.get(NO_LINKS)
        os.environ[NO_LINKS] = "true"
        try:
            client.set_terminated(run_id, status)
        finally:
            if before is None:
                del os.environ[NO_LINKS]
            else:
                os.environ[NO_LINKS] = before


def _params(values):
    return [Param(name, str(value)) for name, value in values.items()]
