"""Training an estimator to its full length, in steps where it can."""

import copy
import inspect
import numbers
import warnings
from dataclasses import dataclass
from typing import Any, ClassVar

import numpy as np
from sklearn.base import BaseEstimator, clone, is_classifier
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline

from rehone._skorch import Epochs, is_net, trains_by_epoch


class StepTrainingWarning(UserWarning):
    """The category of every warning about training in steps."""


@dataclass(frozen=True)
class Checkpoint:
    """A fitted estimator partway through training, or at the end of it."""

    estimator: Any
    step: int | None  # steps trained so far; None if unknown
    complete: bool  # True for the last checkpoint


@dataclass(frozen=True)
class Resume:
    """How a library continues training from an earlier model.

    Parameters
    ----------
    length : str
        The model's parameter for how many steps to train.
    argument : str
        ``fit``'s name for the earlier model.
    default_length : int, optional
        What the library trains when ``length`` is ``None``. Without it, such a
        model has no length of its own and trains ``max_iter`` steps.

    Examples
    --------
    >>> Resume(length="rounds", argument="previous")
    Resume(length='rounds', argument='previous', default_length=None)
    """

    length: str
    argument: str
    default_length: int | None = None

    # Parameters that turn on a model's own early stopping
    _early_stopping: ClassVar = (
        "early_stopping_rounds", "early_stopping_round", "early_stopping")

    def full_length(self, model):
        """The model's own length, or None. Raises if a name is wrong."""
        name = type(model).__name__
        params = model.get_params()
        if self.length not in params:
            raise ValueError(f"{name} has no parameter {self.length!r}, "
                             "which `length` names")
        arguments = inspect.signature(model.fit).parameters
        if self.argument not in arguments and not any(
                a.kind is a.VAR_KEYWORD for a in arguments.values()):
            raise ValueError(f"{name}.fit has no argument {self.argument!r}, "
                             "which `argument` names")
        value = params[self.length]
        return self.default_length if value is None else int(value)

    def fit_to(self, model, previous, done, step, X, y):
        """Train a clone of ``model`` from ``done`` steps to ``step`` in total."""
        chunk = clone(model)
        self._set_length(chunk, step - done)
        chunk.fit(X, y, **({} if previous is None
                           else {self.argument: previous}))
        # Otherwise a clone would train only as long as the last chunk
        self._set_length(chunk, step)
        return chunk

    def _set_length(self, model, value):
        model.set_params(**{self.length: value})

    def _chunk_warning(self, model):
        """Why training ``model`` in chunks changes the result, or None."""
        return None


class PartialFit:
    """Trains one pass over the data per step."""

    _early_stopping = Resume._early_stopping

    def full_length(self, model):
        return None

    def fit_to(self, model, previous, done, step, X, y):
        first = {}
        if previous is None:
            previous = clone(model)
            if is_classifier(model):
                # `detect` lets only `MLPClassifier` have several columns. It
                # takes their numbers
                first = {"classes": np.arange(np.shape(y)[1])
                         if _n_columns(y) > 1 else np.unique(y)}
        for _ in range(step - done):
            previous.partial_fit(X, y, **first)
            first = {}
        return previous


def _n_columns(y):
    return np.shape(y)[1] if np.ndim(y) == 2 else 1


class _Recorder(BaseEstimator):
    """Stands in for a pipeline's last stage and keeps what it would receive."""

    def fit(self, X, y=None):
        self.X_, self.y_ = X, y
        return self


def last_stage(estimator):
    """The model that trains in steps: a pipeline's last stage, or itself."""
    if isinstance(estimator, Pipeline):
        return estimator.steps[-1][1]
    return estimator


def detect(model, y):
    """The built-in adapter for ``model``, or None. Imports no model library."""
    if not hasattr(model, "fit"):  # a pipeline ending in "passthrough"
        return None
    params = model.get_params()
    if is_net(model):
        return Epochs() if trains_by_epoch(model) else None
    # With `max_epochs`, also of a net inside the model, one call trains many
    # epochs. sklearn's `partial_fit` refuses "balanced", and its classifiers
    # disagree on how to name the classes of several outputs.
    if (hasattr(model, "partial_fit")
            and not any(n.split("__")[-1] == "max_epochs" for n in params)
            and params.get("class_weight") != "balanced"
            and (_n_columns(y) == 1 or not is_classifier(model)
                 or isinstance(model, MLPClassifier))):
        return PartialFit()
    arguments = inspect.signature(model.fit).parameters
    # CatBoost has `init_model` too, but not `min_split_gain`
    if "init_model" in arguments and "min_split_gain" in params:
        from rehone._lightgbm import LightGBM, is_random_forest

        return None if is_random_forest(params) else LightGBM()
    # XGBoost's random forests train all their trees in one step
    if ("xgb_model" in arguments and "n_estimators" in params
            and not any(c.__name__.startswith("XGBRF")
                        for c in type(model).__mro__)):
        return Resume("n_estimators", "xgb_model", default_length=100)
    return None


def full_length(adapter, model, max_iter):
    """How long to train, and the model's own length (None if it has none)."""
    own = adapter.full_length(model)
    return (max_iter if own is None else min(own, max_iter)), own


def train_steps(estimator, X, y, *, max_iter, checkpoints=(), steps=None,
                enable_pruning=True):
    """Train a clone of ``estimator``, yielding a `Checkpoint` at each stop.

    Arguments and the model are checked right away; training happens as the
    caller iterates, so leaving the loop stops it.

    Score each checkpoint before asking for the next one: its estimator may be
    the live model, which then trains on.

    Parameters
    ----------
    estimator : estimator or Pipeline
        In a pipeline, the last stage trains in steps and the stages before it
        are fitted once. The object passed in stays unfitted.
    max_iter : int
        The most steps to train, in the model's own unit: trees, epochs or
        passes over the data. A model configured to be shorter keeps its own
        length. It has no effect on a model that gets a plain ``fit``.
    checkpoints : iterable of int
        Steps to stop at. Full length is always the last stop.
    steps : Resume or adapter, optional
        How to train in steps; None detects it.
    enable_pruning : bool
        If False, train in one go, without stops. Boosted models and models
        with an explicit adapter keep the same full length. **Models detected
        through** ``partial_fit`` **do not:** they train ``max_iter`` passes
        with pruning on, and use their own ``fit``, as configured, with it off.
        Turn it off for models that repeated passes don't suit, such as naive
        Bayes, which gains nothing from them and loses its smoothing.
    """
    checkpoints = sorted(set(checkpoints))
    for name, value in [("max_iter", max_iter),
                        *(("checkpoint", c) for c in checkpoints)]:
        if value < 1:
            raise ValueError(f"{name} must be at least 1, got {value}")

    model = last_stage(estimator)
    name = type(model).__name__
    adapter = detect(model, y) if steps is None else steps
    if isinstance(adapter, PartialFit) and not enable_pruning:
        adapter = None
    if adapter is None:
        if enable_pruning:
            _warn(f"{name} can't train in steps: pruning is disabled for it "
                  "and max_iter has no effect")
        return _train_whole(estimator, X, y)

    refuse_early_stopping(adapter, model, "pruning and max_iter control how "
                          "long a model trains")
    full, own = full_length(adapter, model, max_iter)
    if own is not None and own > max_iter:
        _warn(f"max_iter={max_iter} shortens {name}, which is configured for "
              f"{own} steps")
    stops = [c for c in checkpoints if enable_pruning and c < full] + [full]
    if len(stops) > 1 and isinstance(adapter, Resume):
        message = adapter._chunk_warning(model)
        if message:
            _warn(message)
    return _train_in_steps(estimator, clone(model), adapter, stops, X, y)


def _warn(message):
    warnings.warn(message, StepTrainingWarning, stacklevel=3)


def refuse_early_stopping(adapter, model, reason):
    """Raise if the model's own early stopping is on."""
    if isinstance(adapter, Epochs):
        adapter.refuse_early_stopping(model, reason)
    if not isinstance(adapter, (Resume, PartialFit)):
        return  # a user's own adapter knows its library
    params = model.get_params()
    for name in adapter._early_stopping:
        value = params.get(name)
        if isinstance(value, (numbers.Real, np.bool_)) and value > 0:
            raise ValueError(
                f"{type(model).__name__} has its own early stopping on "
                f"({name}={value!r}). Turn it off: {reason}")


def _train_whole(estimator, X, y):
    yield Checkpoint(clone(estimator).fit(X, y), None, True)


def _train_in_steps(estimator, model, adapter, stops, X, y):
    pipeline = None
    if isinstance(estimator, Pipeline):
        pipeline = clone(estimator)
        stage = pipeline.steps[-1][0]
        recorder = _Recorder()
        pipeline.steps[-1] = (stage, recorder)
        pipeline.fit(X, y)
        X, y = recorder.X_, recorder.y_

    fitted, done = None, 0
    for step in stops:
        fitted = adapter.fit_to(model, fitted, done, step, X, y)
        done = step
        if step == stops[-1] and hasattr(adapter, "finish"):
            adapter.finish(model, fitted, X, y)
        result = fitted
        if pipeline is not None:
            result = copy.copy(pipeline)
            result.steps = [*pipeline.steps[:-1], (stage, fitted)]
        yield Checkpoint(result, step, step == stops[-1])
