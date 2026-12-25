"""Choosing configs from earlier sessions."""

import json
from typing import Any, NamedTuple

import numpy as np
from scipy.stats import rankdata

_NOTHING = object()  # None can be a value


class Parent(NamedTuple):
    """An earlier session."""

    run_id: str
    trials: list  # as in its trials.json


class Seed(NamedTuple):
    """An earlier config, fitted to the current space."""

    config: dict
    parent: str  # the run ID


def choose(parents, space, own_values, n_seeds):
    """The best configs of earlier sessions that lie in the current space.

    ``own_values`` holds what a parameter gets that an earlier config lacks.
    Returns the seeds, and texts of warnings about them.
    """
    ranked = []
    for parent in parents:
        completed = [t for t in parent.trials if t["outcome"] == "completed"]
        ranks = rankdata([-t["score"] for t in completed], method="min")
        ranked += [(rank, trial["config"], parent.run_id)
                   for rank, trial in zip(ranks, completed)]
    # Stable: equal ranks keep the order of the parents, then of the file
    ranked.sort(key=lambda entry: entry[0])

    seeds, removed, skipped, unfit = {}, {}, 0, {}
    for _, config, run_id in ranked:
        fitted, reasons = _fit(config, space, own_values)
        if fitted is None:
            skipped += 1
            unfit |= {n: r for n, r in reasons.items() if n not in unfit}
            continue
        form = json_form(fitted)
        if form in seeds:
            continue
        seeds[form] = Seed(fitted, run_id)
        removed.update(dict.fromkeys(_changed(config, space, own_values)))
        if len(seeds) == n_seeds:
            break

    empty = [p.run_id for p in parents
             if p.run_id not in {run_id for *_, run_id in ranked}]
    messages = []
    if empty:
        messages.append(
            f"No completed trials in {', '.join(empty)}. The session may still "
            "be running, or its process was killed")
    if not seeds:
        reasons = "\n".join(dict.fromkeys([*unfit.values(), *messages]))
        raise ValueError(f"No earlier config can be reused.\n{reasons}")
    if skipped:
        messages.append("Skipped earlier configs outside the current search "
                        f"space: {skipped}, because of {_names(unfit)}")
    if len(seeds) < n_seeds:
        messages.append(f"The parents have only {len(seeds)} of {n_seeds} "
                        "configs to reuse")
    if removed:
        messages.append(
            f"No longer searched: {_names(removed)}. Earlier configs are reused "
            "with the estimator's own value, which differs from the earlier one")
    return list(seeds.values()), messages


def _fit(config, space, own_values):
    """One config in the current space, or None and why, by parameter."""
    if not config.keys() & space.keys():
        reason = (f"The earlier configs have {_names(config)}, but the search "
                  f"space has {_names(space)}")
        return None, dict.fromkeys(config, reason)
    fitted, reasons = {}, {}
    for name, distribution in space.items():
        value = _plain(config.get(name, own_values.get(name, _NOTHING)))
        fitted[name] = _within(distribution, value)
        if fitted[name] is not _NOTHING:
            continue
        if name in config:
            reasons[name] = (f"{name!r}: earlier values such as {value!r} are "
                             f"not in {distribution}")
        else:
            found = ("no value" if value is _NOTHING else
                     f"{value!r}, which is not in {distribution}")
            reasons[name] = (f"{name!r} is new in the search space, and the "
                             f"estimator has {found}. Set it on the estimator")
    return (None, reasons) if reasons else (fitted, reasons)


def _within(distribution, value):
    """The value as the distribution gives it, or `_NOTHING` if it doesn't."""
    if value is _NOTHING:
        return _NOTHING
    if hasattr(distribution, "choices"):
        form = json_form(value)
        return next((choice for choice in distribution.choices
                     if form is not None and json_form(choice) == form),
                    _NOTHING)
    if isinstance(value, bool) or not isinstance(value, (int, float)) or (
            not distribution.low <= value <= distribution.high):
        return _NOTHING
    if distribution.step is not None:
        steps = (value - distribution.low) / distribution.step
        if abs(steps - round(steps)) > 1e-8:  # as in Optuna
            return _NOTHING
    return type(distribution.low)(value)


def _changed(config, space, own_values):
    """Parameters no longer searched whose value is another one now."""
    return [name for name, value in config.items() if name not in space
            and json_form(own_values.get(name, _NOTHING)) != json_form(value)]


def json_form(value):
    """A text that is the same for equal values, also after a round trip
    through a JSON file. None for what JSON can't hold."""
    try:
        text = json.dumps(value, default=lambda v: v.item())  # NumPy numbers
    except (AttributeError, TypeError, ValueError):
        return None
    # Read back first, as keys become texts and then sort differently
    return json.dumps(json.loads(text, parse_float=_number), sort_keys=True)


def _number(text):
    number = float(text)
    return int(number) if number.is_integer() else number


def _plain(value):
    return value.item() if isinstance(value, np.generic) else value


def _names(names):
    return ", ".join(repr(name) for name in names)
