"""Finding earlier sessions, and choosing configs from them.

MLflow is imported only when used.
"""

import json
from typing import NamedTuple

import numpy as np
from scipy.stats import rankdata
from sklearn.base import clone

from rehone import _locations

MODES = ("fresh", "warm", "greedy")
_NOTHING = object()  # None can be a value
PASS_A_MODEL = "Pass a fitted model as incumbent instead"


class Parent(NamedTuple):
    """An earlier session."""

    run_id: str
    trials: list  # as in its trials.json
    best: dict | None = None  # its `best_params_`, if its run holds them
    model_type: str | None = None


class Seed(NamedTuple):
    """An earlier config, fitted to the current space."""

    config: dict
    parent: str  # the run ID


def find_sessions(mlflow_config=None, data_label=None, estimator=None):
    """List earlier sessions, for the ``parents`` of a search.

    Only finished sessions, in the experiment that a search with this config
    would record to. It isn't created if it doesn't exist.

    Parameters
    ----------
    mlflow_config : MLflowConfig, optional
        Where the sessions were recorded. ``artifact_location`` is ignored.
    data_label : str, optional
        List only sessions with this label.
    estimator : estimator or Pipeline, optional
        List only sessions that searched this type of model, whatever its
        settings. A pipeline needs the same stages, by name and type. Sessions
        for another target or another net's module can have the same type: tell
        those apart by ``data_label``.

    Returns
    -------
    list of str
        Their run IDs, newest first.

    Examples
    --------
    ::

        parents = find_sessions(data_label="prod")[:3]
        HoldoutSearch(model, space, mode="warm", parents=parents).fit(X, y)
    """
    if estimator is not None and (isinstance(estimator, type)
                                  or not hasattr(estimator, "get_params")):
        raise ValueError("estimator must be a model, such as LGBMClassifier(), "
                         f"got {estimator!r}")
    from mlflow.tracking import MlflowClient

    from rehone import _recording

    config = mlflow_config or _locations.MLflowConfig()
    client = MlflowClient(_locations.tracking(config).value)
    experiment, _ = _locations.find_experiment(config, client)
    if experiment is None:
        return []
    runs, token = [], None
    while token != "":
        page = client.search_runs(
            [experiment.experiment_id],
            "tags.`rehone.session` LIKE '%' and attributes.status = 'FINISHED'",
            order_by=["attributes.start_time DESC"], page_token=token)
        runs += page
        token = page.token or ""
    wanted = {}
    if data_label is not None:
        wanted["rehone.data_label"] = str(data_label)
    if estimator is not None:
        wanted["rehone.model_type"] = _recording.model_type(estimator)
    # Compared here, as a label may hold quotes
    return [run.info.run_id for run in runs
            if wanted.items() <= run.data.tags.items()]


def read_parents(run_ids, server, model_type):
    """Read earlier sessions from an MLflow server, given as a `Location`.

    Returns them, and texts of warnings about them.
    """
    from mlflow.tracking import MlflowClient

    from rehone import _recording

    client = MlflowClient(server.value)
    parents = []
    for run_id in run_ids:
        def mistake(problem):
            return ValueError(f"The parent {run_id!r} {problem}. MLflow server: "
                              f"{server}")

        run = find_run(client, run_id)
        if run is None:
            raise mistake("does not exist")
        tags = run.data.tags
        if "rehone.session" not in tags:
            raise mistake("is not a rehone session")
        content = _recording.read_trials(client, run_id)
        if content is None:
            raise mistake("has no trials.json")
        if content.get("format") != _recording.FORMAT:
            raise mistake("has a trials.json in the unknown format "
                          f"{content.get('format')!r}")
        parents.append(Parent(run_id, content["trials"],
                              _read_config(run.data.params.get("best_params")),
                              tags.get("rehone.model_type")))
    others = dict.fromkeys(p.model_type for p in parents
                           if p.model_type != model_type)
    if not others:
        return parents, []
    return parents, [f"The parents searched another type of model: "
                     f"{'; '.join(map(str, others))}. The estimator is "
                     f"{model_type}"]


def find_run(client, run_id):
    """A run, or None if the server doesn't have it."""
    from mlflow.exceptions import MlflowException

    try:
        return client.get_run(run_id)
    except MlflowException as error:
        if error.error_code not in ("RESOURCE_DOES_NOT_EXIST",
                                    "INVALID_PARAMETER_VALUE"):
            raise
        return None


def _read_config(text):
    """A recorded config, or None if there is none or MLflow cut it off."""
    try:
        config = json.loads(text or "")
    except ValueError:
        return None
    return config if isinstance(config, dict) else None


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
            for name, reason in reasons.items():
                # Two kinds: an earlier value, or the estimator's own
                unfit.setdefault((name, name in config), reason)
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
            "be running, its process was killed, or all its trials failed")
    if not seeds:
        reasons = "\n".join(dict.fromkeys([*unfit.values(), *messages]))
        raise ValueError(f"No earlier config can be reused.\n{reasons}")
    if skipped:
        messages.append("Skipped earlier configs outside the current search "
                        f"space: {skipped}, because of "
                        f"{_names(dict.fromkeys(name for name, _ in unfit))}")
    if len(seeds) < n_seeds:
        messages.append(f"The parents have only {len(seeds)} of {n_seeds} "
                        "configs to reuse")
    if removed:
        messages.append(
            f"No longer searched: {_names(removed)}. Earlier configs are reused "
            "with the estimator's own value, which differs from the earlier one")
    return list(seeds.values()), messages


def first_best(parents):
    """The first parent with a completed trial, with its best config filled in
    and without its trials. None if there is no such parent."""
    for parent in parents:
        best = parent.best
        completed = [t for t in parent.trials if t["outcome"] == "completed"]
        if best is None and completed:
            best = max(completed, key=lambda trial: trial["score"])["config"]
        if best is not None:
            return parent._replace(trials=[], best=best)
    return None


def restore(parent, space, estimator, model_type):
    """The best config of a parent, for `set_params` of the estimator.

    Unlike in `choose`, values may lie outside the space: this stands for the
    model that session gave.
    """
    if parent.model_type != model_type:
        raise ValueError(
            f"The parent {parent.run_id!r} searched another type of model: "
            f"{parent.model_type}. The estimator is {model_type}. "
            f"{PASS_A_MODEL}")
    own_values = estimator.get_params()
    config = {}
    for name, value in parent.best.items():
        if isinstance(value, (list, dict)):  # may have been a tuple
            form = json_form(value, exact=True)
            known = [*getattr(space.get(name), "choices", ()),
                     own_values.get(name)]
            value = next((v for v in known
                          if json_form(v, exact=True) == form), _NOTHING)
        if value is _NOTHING:
            raise ValueError(
                f"The parent {parent.run_id!r} had {name!r} as {form}, which is "
                "neither in the search space nor set on the estimator. JSON may "
                f"have changed its type. {PASS_A_MODEL}")
        config[name] = value
    try:
        clone(estimator).set_params(**config)
    # sklearn gives the others for a parameter of a stage that isn't there
    except (AttributeError, TypeError, ValueError) as error:
        raise ValueError(
            f"The estimator doesn't accept the best config of the parent "
            f"{parent.run_id!r}, {config}: {error}. {PASS_A_MODEL}") from error
    return config


def same_config(one, other, estimator):
    """Whether both set the same values on the estimator."""
    own_values = estimator.get_params()

    def form(config, name):
        value = config.get(name, own_values.get(name, _NOTHING))
        return json_form(value, exact=True)

    return all(form(one, name) == form(other, name) for name in one | other)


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
    low, high, step = distribution.low, distribution.high, distribution.step
    slack = 1e-8 * (step or 0)  # for the rounding error of a step
    if isinstance(value, bool) or not isinstance(value, (int, float)) or (
            not low - slack <= value <= high + slack):
        return _NOTHING
    if step is not None:
        steps = (value - low) / step
        if abs(steps - round(steps)) > 1e-8:  # as in Optuna
            return _NOTHING
        # The same number as Optuna's: 0.1 + 5 * 0.1 is not quite 6 * 0.1
        value = min(low + round(steps) * step, high)
    return type(low)(value)


def _changed(config, space, own_values):
    """Parameters no longer searched whose value is another one now."""
    return [name for name, value in config.items() if name not in space
            and json_form(own_values.get(name, _NOTHING)) != json_form(value)]


def json_form(value, exact=False):
    """A text that is the same for equal values, also after a round trip
    through a JSON file. None for what JSON can't hold. ``exact`` keeps 1 and
    1.0 apart, which some models do."""
    try:
        text = json.dumps(value, default=lambda v: v.item())  # NumPy numbers
    except (AttributeError, TypeError, ValueError):
        return None
    # Read back first, as keys become texts and then sort differently
    return json.dumps(json.loads(
        text, parse_float=None if exact else _number), sort_keys=True)


def _number(text):
    number = float(text)
    return int(number) if number.is_integer() else number


def _plain(value):
    return value.item() if isinstance(value, np.generic) else value


def _names(names):
    return ", ".join(repr(name) for name in names)
