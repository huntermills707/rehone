"""Checking that a model trains correctly in steps."""

import warnings
from dataclasses import dataclass

import numpy as np

from rehone._steps import (
    StepTrainingWarning,
    detect,
    full_length,
    last_stage,
    train_steps,
)

TOLERANCE = 1e-5  # relative to the range of the predictions


@dataclass(frozen=True)
class StepCheck:
    """What `check_steps` found."""

    predictions_match: bool
    largest_gap: float  # largest difference between two predictions
    steps_match: bool | None  # None without a way to count steps


def check_steps(estimator, X, y, steps=None, max_iter=30, count=None):
    """Compare training in three chunks with training in one go.

    Both models are trained on, and then predict, the rows of ``X``. A
    difference is reported, not raised: some models, such as LightGBM with row
    sampling, legitimately differ. Set ``random_state`` on every stage that
    draws at random, or the two runs differ for that reason alone.

    Parameters
    ----------
    estimator : estimator or Pipeline
        The model to check. It stays unfitted.
    steps : Resume or adapter, optional
        How to train in steps; None detects it.
    max_iter : int
        The most steps to train. The default keeps the check quick.
    count : callable, optional
        Takes a fitted model (a pipeline's last stage) and returns how many
        steps it holds. Count what was trained, such as trees, rather than
        reading the length parameter back.

    Returns
    -------
    StepCheck
        With ``predictions_match``, ``largest_gap`` and ``steps_match``, which
        is None without ``count``.

    Examples
    --------
    ::

        check_steps(LGBMRegressor(), X, y,
                    count=lambda model: model.booster_.num_trees())
    """
    model = last_stage(estimator)
    adapter = detect(model, y) if steps is None else steps
    if adapter is None:
        raise ValueError(f"{type(model).__name__} can't train in steps, so "
                         "there is no adapter to check. Pass `steps`")
    full, _ = full_length(adapter, model, max_iter)
    if full < 3:
        raise ValueError(f"Three chunks need at least 3 steps, got {full}")

    def train(checkpoints):
        *_, last = train_steps(estimator, X, y, max_iter=max_iter,
                               checkpoints=checkpoints, steps=adapter)
        return last.estimator

    with warnings.catch_warnings():
        # The result already says what these warn about
        warnings.simplefilter("ignore", StepTrainingWarning)
        models = train((full // 3, 2 * full // 3)), train(())

    chunked, whole = (_predict(fitted, X) for fitted in models)
    if np.issubdtype(whole.dtype, np.number):
        gap = float(np.max(np.abs(chunked - whole)))
        match = gap <= TOLERANCE * float(np.ptp(whole))
    else:  # labels
        gap = float(np.any(chunked != whole))
        match = gap == 0
    steps_match = None
    if count is not None:
        steps_match = all(count(last_stage(m)) == full for m in models)
    return StepCheck(match, gap, steps_match)


def _predict(fitted, X):
    for method in ("predict_proba", "decision_function", "predict"):
        if hasattr(fitted, method):
            return np.asarray(getattr(fitted, method)(X))
    raise TypeError(f"{type(fitted).__name__} has no way to predict")
