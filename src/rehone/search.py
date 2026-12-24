"""Searching for the best config of an estimator."""

import json
import math
import numbers
import re
import warnings
from fractions import Fraction
from itertools import islice

import numpy as np
from scipy.stats import rankdata
from sklearn.base import BaseEstimator, clone
from sklearn.exceptions import FitFailedWarning
from sklearn.metrics import check_scoring
from sklearn.model_selection import check_cv
from sklearn.utils import indexable
from sklearn.utils.validation import _num_samples

from rehone import _locations
from rehone._steps import StepTrainingWarning, train_steps


class HoldoutSearch(BaseEstimator):
    """TODO"""

    def __init__(self, estimator, param_distributions, *, n_trials=30,
                 n_startup_trials=10, scoring=None, validation=0.2,
                 random_state=None, max_iter=1000, enable_pruning=True,
                 steps=None, grace_period=10, reduction_factor=3,
                 resources_per_trial=None, max_concurrent_trials=4,
                 mlflow_config=None, ray_config=None, data_label=None):
        self.estimator = estimator
        self.param_distributions = param_distributions
        self.n_trials = n_trials
        self.n_startup_trials = n_startup_trials
        self.scoring = scoring
        self.validation = validation
        self.random_state = random_state
        self.max_iter = max_iter
        self.enable_pruning = enable_pruning
        self.steps = steps
        self.grace_period = grace_period
        self.reduction_factor = reduction_factor
        self.resources_per_trial = resources_per_trial
        self.max_concurrent_trials = max_concurrent_trials
        self.mlflow_config = mlflow_config
        self.ray_config = ray_config
        self.data_label = data_label

    def fit(self, X, y, groups=None):
        """Search, then train the best config on all rows.

        Parameters
        ----------
        X : array, DataFrame, sparse matrix or list
            One entry per row.
        y : array or Series
            The target.
        groups : array, optional
            One label per row, passed only to the splitter in ``validation``.

        Returns
        -------
        HoldoutSearch
            This search, with its results.
        """
        # What can fail without training fails first
        self._check_numbers()
        space = _check_space(self.param_distributions)
        X, y = indexable(X, y)
        training, validation = _split(self.validation, X, y, groups)
        if isinstance(self.scoring, (list, tuple, set, dict)):
            raise ValueError("scoring must be one scorer, got "
                             f"{self.scoring!r}")
        scorer = check_scoring(self.estimator, self.scoring)
        checkpoints = _pruning_steps(
            self.grace_period, self.reduction_factor, self.max_iter)
        options = {"max_iter": self.max_iter, "checkpoints": checkpoints,
                   "steps": self.steps, "enable_pruning": self.enable_pruning}
        given = set()
        self._warn(self._check_model(space, X, y, options), given)

        ray_config = self.ray_config or _locations.RayConfig()
        mlflow_config = self.mlflow_config or _locations.MLflowConfig()
        address = _locations.connect(ray_config)
        # These import Ray, which `connect` prepares
        from mlflow.tracking import MlflowClient

        from rehone import _recording, _trials

        resources = _check_resources(self.resources_per_trial)
        storage = _locations.storage_path(ray_config)
        server = _locations.tracking(mlflow_config)
        task = _trials.Task(self.estimator, X, y, training, validation, scorer,
                            options, resources)
        with _trials.held(task) as fetch:
            client = MlflowClient(server.value)
            experiment_id, experiment, artifacts = _locations.experiment(
                mlflow_config, client)
            locations = "\n".join([
                f"MLflow server: {server}", f"Experiment: {experiment}",
                f"Artifact location: {artifacts}", f"Ray address: {address}",
                f"Ray storage path: {storage}"])
            print(locations, flush=True)
            tags = {"rehone.session": type(self).__name__,
                    "rehone.model_type": _recording.model_type(self.estimator),
                    "rehone.locations": locations}
            if self.data_label is not None:
                tags["rehone.data_label"] = str(self.data_label)
            with _recording.session(
                    client, experiment_id, space=space, tags=tags,
                    settings=self._settings(X)) as session:
                trials, messages = _trials.run_trials(
                    fetch, space, resources, n_trials=self.n_trials,
                    n_startup_trials=self.n_startup_trials,
                    seed=self.random_state,
                    max_concurrent_trials=self.max_concurrent_trials,
                    pruning={"max_t": self.max_iter,
                             "grace_period": self.grace_period,
                             "reduction_factor": self.reduction_factor}
                    if self.enable_pruning and checkpoints else None,
                    storage_path=storage.value,
                    name=f"rehone-{session.run_id}", on_end=session.add)
                self._warn(messages, given)
                best = _best(trials)
                session.add_best(best)
                fitted = _trials.refit(fetch, best.config, resources)

        self.best_params_ = best.config
        self.best_score_ = best.score
        self.best_estimator_ = fitted
        self.cv_results_ = _results(trials)
        self.run_id_ = session.run_id
        return self

    def _check_numbers(self):
        for name, least in [("n_trials", 1), ("n_startup_trials", 0),
                            ("max_concurrent_trials", 1), ("max_iter", 1),
                            ("grace_period", 1), ("reduction_factor", 2)]:
            value = getattr(self, name)
            if not isinstance(value, numbers.Integral) or value < least:
                raise ValueError(f"{name} must be a whole number of at least "
                                 f"{least}, got {value!r}")
        if not isinstance(self.random_state, (numbers.Integral, type(None))):
            raise ValueError("random_state must be a whole number or None, "
                             f"got {self.random_state!r}")

    def _check_model(self, space, X, y, options):
        """Try one config without training. Returns its warnings' texts."""
        config = {name: d.choices[0] if hasattr(d, "choices") else d.low
                  for name, d in space.items()}
        model = clone(self.estimator).set_params(**config)
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            train_steps(model, X, y, **options)
        return [str(w.message) for w in caught
                if issubclass(w.category, StepTrainingWarning)]

    def _warn(self, messages, given):
        """Give each warning once, for the line that called `fit`.

        Texts that differ only in their numbers count as the same.
        """
        for message in messages:
            kind = re.sub(r"\d+", "#", message)
            if kind not in given:
                given.add(kind)
                warnings.warn(message, StepTrainingWarning, stacklevel=3)

    def _settings(self, X):
        from rehone._recording import describe

        settings = self.get_params(deep=False)
        for name in ("param_distributions", "mlflow_config", "ray_config",
                     "data_label"):
            del settings[name]
        settings["estimator"] = describe(self.estimator)
        settings["n_rows"] = _num_samples(X)
        if len(getattr(X, "shape", ())) > 1:
            settings["n_columns"] = X.shape[1]
        return settings


def _check_space(param_distributions):
    from optuna.distributions import BaseDistribution

    space = dict(param_distributions)
    if not space:
        raise ValueError("param_distributions is empty")
    for name, distribution in space.items():
        if not isinstance(distribution, BaseDistribution):
            raise ValueError(f"{name!r} needs an Optuna distribution, got "
                             f"{distribution!r}")
        for choice in getattr(distribution, "choices", ()):
            try:
                json.dumps(choice)
            except (TypeError, ValueError) as error:
                raise ValueError(
                    f"The choice {choice!r} of {name!r} can't be recorded, "
                    "because it can't be written as JSON") from error
    return space


def _split(validation, X, y, groups):
    """The positions of the training rows and of the validation rows."""
    rows = np.arange(_num_samples(X))
    if groups is not None and _num_samples(groups) != len(rows):
        raise ValueError(f"groups has {_num_samples(groups)} labels for "
                         f"{len(rows)} rows")
    if isinstance(validation, numbers.Real):
        if not 0 < validation < 1:
            raise ValueError("validation must be a fraction between 0 and 1 "
                             f"or a splitter, got {validation!r}")
        if groups is not None:
            raise ValueError("A fraction for validation ignores groups. Use a "
                             "splitter such as GroupShuffleSplit(n_splits=1)")
        # Exact, as 0.07 * 100 is a little more than 7
        first = len(rows) - math.ceil(Fraction(str(validation)) * len(rows))
        split = rows[:first], rows[first:]
    else:
        splits = list(islice(check_cv(validation).split(X, y, groups), 2))
        if len(splits) != 1:
            raise ValueError(
                "A holdout search needs exactly one split, but validation="
                f"{validation!r} gives {'several' if splits else 'none'}. "
                "sklearn's shuffle splitters take n_splits=1")
        # Also turns masks into positions, and refuses rows that don't exist
        split = [rows[np.asarray(side, dtype=None if len(side) else int)]
                 for side in splits[0]]
    for name, side in zip(("training", "validation"), split):
        if len(side) == 0:
            raise ValueError(f"validation={validation!r} leaves no {name} rows")
    return split


def _pruning_steps(grace_period, reduction_factor, max_iter):
    """The steps at which Ray's `ASHAScheduler` compares trials."""
    steps = []
    while grace_period < max_iter:
        steps.append(grace_period)
        grace_period *= reduction_factor
    return steps


def _check_resources(resources):
    """The resources of a trial. Ray would wait forever for a machine that
    doesn't exist."""
    import ray

    # Ray Tune's names; machines use Ray's
    short = {"CPU": "cpu", "GPU": "gpu"}
    resources = {short.get(name, name): amount
                 for name, amount in (resources or {"cpu": 1}).items()}
    machines = [{short.get(name, name): amount
                 for name, amount in node["Resources"].items()}
                for node in ray.nodes() if node["Alive"]]
    if not any(all(machine.get(name, 0) >= amount
                   for name, amount in resources.items())
               for machine in machines):
        raise ValueError(f"No machine in the Ray cluster has {resources} for "
                         "a trial")
    return resources


def _best(trials):
    failed = [t for t in trials if t.error is not None]
    completed = [t for t in trials if t.score is not None]
    if not completed:
        first = failed[0].error if failed else "none"
        raise RuntimeError(f"No trial completed, and {len(failed)} of "
                           f"{len(trials)} failed. The first error:\n{first}")
    if failed:
        warnings.warn(f"{len(failed)} of {len(trials)} trials failed. The "
                      f"first error:\n{failed[0].error}", FitFailedWarning,
                      stacklevel=3)
    return max(completed, key=lambda trial: trial.score)


def _results(trials):
    """One entry per trial, in the order they started."""
    def column(name):
        return np.array([getattr(t, name) for t in trials], dtype=float)

    scores = column("score")
    return {"params": [t.config for t in trials],
            "mean_test_score": scores,
            "rank_test_score": rankdata(-scores, method="min",
                                        nan_policy="omit"),
            "outcome": np.array([t.outcome for t in trials]),
            "steps": column("steps"),
            "last_score": column("last_score")}
