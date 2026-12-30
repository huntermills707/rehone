"""Searching for the best config of an estimator."""

import copy
import json
import math
import numbers
import re
import warnings
from dataclasses import dataclass
from fractions import Fraction
from itertools import islice
from typing import Any

import numpy as np
from scipy.stats import rankdata
from sklearn.base import BaseEstimator, clone, is_classifier
from sklearn.exceptions import FitFailedWarning
from sklearn.metrics import check_scoring
from sklearn.model_selection import check_cv
from sklearn.utils import indexable
from sklearn.utils.validation import _num_samples, check_is_fitted

from rehone import _locations, _seeds
from rehone._skorch import held_back_warning, is_net
from rehone._steps import (
    Resume, StepTrainingWarning, detect, last_stage, refuse_early_stopping,
    train_steps,
)


@dataclass(frozen=True)
class Comparison:
    """What `challenger` found."""

    estimator: Any  # the search's `best_estimator_`
    config: dict
    score: float
    incumbent: Any  # the model it was compared with
    incumbent_score: float
    gain: float  # positive if the new model scored higher
    is_better: bool  # whether the gain is larger than `min_gain`
    parent_run_id: str | None  # None for a model passed as `incumbent`


class _Search(BaseEstimator):
    """What all searches share.

    A subclass has its own `__init__`, from which sklearn reads the parameters,
    and says how a config is scored: `_splits`, `_training` and `_columns`.
    """

    # The numbers to check, and the least each may be
    _least = {"n_trials": 1, "n_startup_trials": 0,
              "max_concurrent_trials": 1, "n_seeds": 1}

    def _splits(self, X, y, groups):
        """Pairs of positions: the training rows and the validation rows."""
        raise NotImplementedError

    def _training(self):
        """Options for `train_steps`, or None for a plain `fit`, and arguments
        for pruning or None."""
        raise NotImplementedError

    def _columns(self, trials):
        """The columns of `cv_results_` that only this search has."""
        raise NotImplementedError

    def fit(self, X, y, groups=None):
        """Search, then train the best config on all rows.

        Parameters
        ----------
        X : array, DataFrame, sparse matrix or list
            One entry per row.
        y : array, Series or None
            The target. None for a model that needs none.
        groups : array, optional
            One label per row, passed only to the splitter in ``validation`` or
            ``cv``. Never a feature. An error if ``validation`` is a fraction,
            or ``cv`` a whole number.

        Returns
        -------
        self
            This search, with its results.
        """
        # What can fail without training fails first
        self._check_numbers()
        self._check_parents()
        space = _check_space(self.param_distributions)
        X, y = indexable(X, y)
        splits = self._splits(X, y, groups)
        if isinstance(self.scoring, (list, tuple, set, dict)):
            raise ValueError("scoring must be one scorer, got "
                             f"{self.scoring!r}")
        # A clone, as a fitted net may be impossible to load in a Ray process
        estimator = clone(self.estimator)
        scorer = check_scoring(estimator, self.scoring)
        options, pruning = self._training()
        given = set()
        config = {name: d.choices[0] if hasattr(d, "choices") else d.low
                  for name, d in space.items()}
        self._warn(self._check_model(config, X, y, options), given)

        ray_config = self.ray_config or _locations.RayConfig()
        mlflow_config = self.mlflow_config or _locations.MLflowConfig()
        server = _locations.tracking(mlflow_config)
        seeds, earlier = ([], None) if self.mode == "fresh" else (
            self._seeds(server, space))
        n_trials = len(seeds) if self.mode == "greedy" else self.n_trials
        address = _locations.connect(ray_config)
        # These import Ray, which `connect` prepares
        from mlflow.tracking import MlflowClient

        from rehone import _recording, _trials

        resources = _check_resources(self.resources_per_trial)
        storage = _locations.storage_path(ray_config)
        task = _trials.Task(estimator, X, y, splits, scorer, options,
                            resources)
        with _trials.held(task) as fetch:
            # A user's own adapter may return another kind of model
            if is_net(last_stage(estimator)) and (
                    options is None or options["steps"] is None):
                _trials.check_net(fetch, config, resources)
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
                    "rehone.locations": locations, "rehone.mode": self.mode}
            if seeds:
                tags["rehone.parents"] = ",".join(self.parents)
            if self.data_label is not None:
                tags["rehone.data_label"] = str(self.data_label)
            with _recording.session(
                    client, experiment_id, space=space, tags=tags,
                    settings={**self._settings(X, options),
                              "n_trials": n_trials},
                    seeds=seeds) as session:
                trials, messages = _trials.run_trials(
                    fetch, space, resources, n_trials=n_trials,
                    first_configs=[seed.config for seed in seeds],
                    n_startup_trials=self.n_startup_trials,
                    seed=self.random_state,
                    max_concurrent_trials=int(self.max_concurrent_trials),
                    pruning=pruning, verbose=int(self.verbose),
                    storage_path=storage.value,
                    name=f"rehone-{session.run_id}", on_end=session.add)
                self._warn(messages, given)
                best = _best(trials)
                session.add_best(best)
                fitted = _trials.refit(fetch, best.config, resources)

        self.best_index_ = next(i for i, t in enumerate(trials) if t is best)
        self.best_params_ = best.config
        self.best_score_ = best.score
        self.best_estimator_ = fitted
        self.cv_results_ = {**_results(trials), **self._columns(trials)}
        self.run_id_ = session.run_id
        # For `challenger`
        self._task = task
        self._earlier = earlier
        return self

    def challenger(self, X_test, y_test, incumbent=None, min_gain=0.0):
        """Compare ``best_estimator_`` with the model it would replace.

        Both are scored on the same rows, with the scorer of the search. The
        comparison is recorded in the search's MLflow run, in place of an
        earlier one. Nothing is promoted or deployed.

        Parameters
        ----------
        X_test, y_test : as for ``fit``
            Rows that neither model has seen. ``best_estimator_`` was trained on
            all rows passed to ``fit``, including the validation rows.
        incumbent : fitted estimator, optional
            Such as the model in production. None trains the best config of the
            first parent again, on the data passed to ``fit`` and with the same
            resources as ``best_estimator_``. So list the session whose config
            is in use first. That needs the training data, which a search
            restored from a pickle doesn't have.
        min_gain : float
            The gain must be larger than this to count as better, in the units
            of the scorer. With 0, a model "wins" against an equal one about
            half of the time, and on few test rows by more.

        Returns
        -------
        result
            With ``estimator``, ``config`` and ``score`` of the new model,
            ``incumbent`` and ``incumbent_score``, the ``gain``, ``is_better``,
            and ``parent_run_id``: the session that the incumbent's config came
            from, or None for a model passed as ``incumbent``.

        Examples
        --------
        ::

            result = search.challenger(X_test, y_test, min_gain=0.005)
            model = result.estimator if result.is_better else result.incumbent
        """
        if not isinstance(min_gain, numbers.Real) or not (
                0 <= min_gain < math.inf):
            raise ValueError("min_gain must be a finite number of at least 0, "
                             f"got {min_gain!r}")
        check_is_fitted(self, "run_id_")
        X_test, y_test = indexable(X_test, y_test)
        scorer = check_scoring(self.estimator, self.scoring)
        parent, config = None, None  # config: what has to be trained
        if incumbent is None:
            parent, config = self._incumbent_config()
            if config is None:
                incumbent = self.best_estimator_

        from mlflow.tracking import MlflowClient

        from rehone import _recording

        server = _locations.tracking(
            self.mlflow_config or _locations.MLflowConfig())
        client = MlflowClient(server.value)
        run = _seeds.find_run(client, self.run_id_)
        if run is None or run.info.lifecycle_stage == "deleted":
            raise ValueError(
                f"The run {self.run_id_!r} of this search "
                f"{'does not exist' if run is None else 'was deleted'}. "
                f"MLflow server: {server}")

        score = _test_score(scorer, self.best_estimator_, X_test, y_test,
                            "best_estimator_")
        if config is not None:
            incumbent = self._train(config)
        incumbent_score = score if incumbent is self.best_estimator_ else (
            _test_score(scorer, incumbent, X_test, y_test, "the incumbent"))
        # Two infinite scores have no difference
        gain = 0.0 if score == incumbent_score else score - incumbent_score
        result = Comparison(
            self.best_estimator_, self.best_params_, score, incumbent,
            incumbent_score, gain, bool(gain > min_gain),
            parent and parent.run_id)
        _recording.add_comparison(client, self.run_id_, result, min_gain)
        return result

    def _incumbent_config(self):
        """The first parent, and its best config. None instead of the config if
        it is the best one of this search too."""
        from rehone._recording import model_type

        parent = self._earlier
        if parent is None:
            raise ValueError("This search has no parents to compare with. "
                             f"{_seeds.PASS_A_MODEL}")
        config = _seeds.restore(parent, self.param_distributions,
                                self.estimator, model_type(self.estimator))
        if _seeds.same_config(config, self.best_params_, self.estimator):
            return parent, None
        if not hasattr(self, "_task"):
            raise ValueError(
                "The training data isn't stored with a pickle or a copy of a "
                f"search, so the best config of the parent {parent.run_id!r} "
                f"can't be trained. {_seeds.PASS_A_MODEL}")
        return parent, config

    def _train(self, config):
        """Train a config as `fit` trains the best one."""
        _locations.connect(self.ray_config or _locations.RayConfig())
        from rehone import _trials  # imports Ray, which `connect` prepares

        resources = _check_resources(self._task.resources)
        with _trials.held(self._task) as fetch:
            return _trials.refit(fetch, config, resources)

    def __getstate__(self):
        # A copy, as this can be the object's own `__dict__`
        state = dict(super().__getstate__())
        state.pop("_task", None)  # holds the training data
        return state

    def _check_numbers(self):
        for name, least in self._least.items():
            value = getattr(self, name)
            if not isinstance(value, numbers.Integral) or value < least:
                raise ValueError(f"{name} must be a whole number of at least "
                                 f"{least}, got {value!r}")
        seed = self.random_state
        if seed is not None and not (
                isinstance(seed, numbers.Integral) and 0 <= seed < 2**32):
            raise ValueError("random_state must be None or a whole number from "
                             f"0 to 2**32 - 1, got {seed!r}")
        if not isinstance(self.verbose, numbers.Integral) or not (
                0 <= self.verbose <= 2):
            raise ValueError(f"verbose must be 0, 1 or 2, got {self.verbose!r}")

    def _check_parents(self):
        mode, parents = self.mode, self.parents
        if mode not in _seeds.MODES:
            raise ValueError(f"mode must be one of {', '.join(_seeds.MODES)}, "
                             f"got {mode!r}")
        if not isinstance(parents, (list, tuple, np.ndarray)) or not all(
                isinstance(run_id, str) for run_id in parents):
            raise ValueError("parents must be a list of run IDs, got "
                             f"{parents!r}")
        if mode == "fresh" and len(parents):
            raise ValueError("mode='fresh' uses no parents. Use 'warm' or "
                             "'greedy' to start from them")
        if mode != "fresh" and not len(parents):
            raise ValueError(f"mode={mode!r} needs parents: the run IDs of "
                             "earlier sessions, such as find_sessions() gives")
        if mode == "warm" and self.n_seeds > self.n_trials:
            raise ValueError(f"n_seeds={self.n_seeds} is more than n_trials="
                             f"{self.n_trials}, which counts the reused configs")

    def _seeds(self, server, space):
        """The configs to start from, and the first parent with its best one.
        Gives the warnings about them."""
        from rehone._recording import model_type

        parents, messages = _seeds.read_parents(
            self.parents, server, model_type(self.estimator))
        for message in messages:
            warnings.warn(message, stacklevel=3)
        seeds, messages = _seeds.choose(
            parents, space, self.estimator.get_params(), self.n_seeds)
        for message in messages:
            warnings.warn(message, stacklevel=3)
        return seeds, _seeds.first_best(parents)

    def _check_model(self, config, X, y, options):
        """Try one config without training. Returns its warnings' texts."""
        model = clone(self.estimator).set_params(**config)
        net = last_stage(model)
        held_back = held_back_warning(net) if is_net(net) else None
        messages = [held_back] if held_back else []
        if options is None:
            _check_plain_fit(net, y)
            return messages
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            train_steps(model, X, y, **options)
        return messages + [str(w.message) for w in caught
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

    def _settings(self, X, options):
        from rehone._recording import describe

        settings = self.get_params(deep=False)
        for name in ("param_distributions", "mlflow_config", "ray_config",
                     "data_label", "parents", "verbose"):
            del settings[name]
        if options is not None:
            settings["enable_pruning"] = options["enable_pruning"]
        settings["estimator"] = describe(self.estimator)
        settings["n_rows"] = _num_samples(X)
        if len(getattr(X, "shape", ())) > 1:
            settings["n_columns"] = X.shape[1]
        return settings


class HoldoutSearch(_Search):
    """Search for the best config of an estimator on one validation split.

    Trials run on Ray, Optuna picks the configs, poor trials are stopped early,
    and MLflow records the session. The best config is then trained again on all
    rows. Use ``best_estimator_`` to predict.

    Parameters
    ----------
    estimator : estimator or Pipeline
        The model to tune. It stays unfitted.
    param_distributions : dict
        Parameter names, such as ``"model__learning_rate"`` for a pipeline's
        stage, and their Optuna distributions. Categorical choices must be
        JSON values or tuples. Relative paths don't work: trials run in
        another folder.
    n_trials : int
        How many configs to try. In ``greedy`` mode, the number of reused
        configs replaces it.
    n_startup_trials : int
        Configs are random until this many trials have ended without failing,
        and guided by earlier results after that.
    scoring : str or callable, optional
        Any sklearn scorer; higher is better. None uses the model's ``score``.
    validation : float, splitter or list
        The rows every trial is scored on; it trains on the others.

        - A fraction takes the **last** rows, in the order given, and never
          shuffles. The default fits rows sorted by time. Rows sorted by class
          need another choice.
        - Any splitter with exactly one split, such as
          ``ShuffleSplit(n_splits=1)``, ``GroupShuffleSplit(n_splits=1)``,
          ``PredefinedSplit`` or an object with a ``split`` method. sklearn's
          shuffle splitters make several by default.
        - A list with one pair of arrays of row positions.

        Choosing a split that doesn't leak is up to you. Without a
        ``random_state``, a random splitter gives the next search other rows.
    random_state : int, optional
        Seeds the choice of configs, not the model. A search repeats exactly
        only with ``max_concurrent_trials=1`` and a seeded model, because the
        order in which trials end changes what is tried next. A ``warm`` search
        with the seed of its parent draws the parent's random configs again:
        use None or another seed for new ones.
    max_iter : int
        The most steps a model may train: trees, epochs or passes over the
        data. A model configured to be shorter keeps its own length. Models
        that train through ``partial_fit``, such as ``SGDClassifier``, train
        exactly this many passes while pruning is on, so 100 or fewer may suit
        them better. It has no effect on a model that gets a plain ``fit``.
    enable_pruning : bool, optional
        Stop poor trials early. None means yes, except in ``greedy`` mode, so
        that every reused config trains to full length and can be reused again.
    steps : Resume or adapter, optional
        How the model trains in steps. None detects it.
    grace_period : int
        The first step at which trials are compared.
    reduction_factor : int
        The next comparisons are at this many times the last one: 10, 30, 90
        and so on. At each, only about one in ``reduction_factor`` trials
        goes on, so **few trials complete**: in a small search the best may be
        one of two or three. ``cv_results_["outcome"]`` shows how many did.
    resources_per_trial : dict, optional
        What each trial reserves, such as ``{"cpu": 4, "gpu": 1}``. None
        reserves 1 CPU. Where the model's ``n_jobs`` is unset, it uses the
        reserved CPUs. A reserved GPU is used only by a model that is set to,
        such as with ``device="cuda"``.
    max_concurrent_trials : int
        How many trials may run at once.
    verbose : {0, 1, 2}
        How much of Ray's progress to print. 0 prints none, except for trials
        that fail. 1 shows each trial as it starts and ends, or only a status
        table in a notebook, and 2 shows more.
    mlflow_config : MLflowConfig, optional
        Where sessions are recorded.
    ray_config : RayConfig, optional
        Where trials run.
    data_label : str, optional
        A label for the session, such as ``"prod"`` or ``"sample"``.
    mode : {"fresh", "warm", "greedy"}
        What to start from. Earlier configs are trained and scored on the
        current data like any others.

        - ``fresh`` uses no earlier session.
        - ``warm`` tries the best earlier configs first, then searches on,
          guided by them. ``n_trials`` counts both. Earlier configs can be
          pruned too.
        - ``greedy`` trains the best earlier configs only. Without pruning,
          models that train through ``partial_fit`` use their own ``fit``, so
          they may train another number of passes than in the parent session;
          ``enable_pruning=True`` trains them as before.
    parents : list of str
        Run IDs of earlier sessions, on the MLflow server this search records
        to: see `find_sessions` and ``run_id_``. Every parent's best config
        comes first, then every second best, and so on; among equals, the parent
        listed first. **Only trials that completed can be reused**, so pruning
        leaves fewer to choose from.
    n_seeds : int
        The most earlier configs to reuse. Those with a value outside the
        current space are skipped. A parameter they lack takes the estimator's
        own value, which must lie in the space: set it on the estimator.

    Attributes
    ----------
    best_index_ : int
        The position in ``cv_results_`` of the trial that gave ``best_params_``.
    best_params_ : dict
        The config with the highest score among trials that trained to full
        length.
    best_score_ : float
        That trial's score on the validation rows.
    best_estimator_ : estimator
        The best config, trained on all rows, including the validation rows. It
        has no score of its own.
    cv_results_ : dict
        One entry per trial: ``params``, ``mean_test_score``,
        ``rank_test_score``, ``outcome`` (completed, pruned or failed),
        ``steps`` and ``last_score``. Only completed trials have a score and a
        rank. What doesn't exist, or is unknown, is NaN.
    run_id_ : str
        The session's MLflow run.

    Examples
    --------
    ::

        space = {"learning_rate": FloatDistribution(0.01, 0.3, log=True)}
        search = HoldoutSearch(LGBMClassifier(n_estimators=300), space)
        search.fit(X, y).best_estimator_.predict(X_new)
    """

    _least = {**_Search._least,
              "max_iter": 1, "grace_period": 1, "reduction_factor": 2}

    def __init__(self, estimator, param_distributions, *, n_trials=30,
                 n_startup_trials=10, scoring=None, validation=0.2,
                 random_state=None, max_iter=1000, enable_pruning=None,
                 steps=None, grace_period=10, reduction_factor=3,
                 resources_per_trial=None, max_concurrent_trials=4, verbose=0,
                 mlflow_config=None, ray_config=None, data_label=None,
                 mode="fresh", parents=(), n_seeds=5):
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
        self.verbose = verbose
        self.mlflow_config = mlflow_config
        self.ray_config = ray_config
        self.data_label = data_label
        self.mode = mode
        self.parents = parents
        self.n_seeds = n_seeds

    def _splits(self, X, y, groups):
        return [_split(self.validation, X, y, groups)]

    def _training(self):
        enable_pruning = self.enable_pruning
        if enable_pruning is None:
            enable_pruning = self.mode != "greedy"
        checkpoints = _pruning_steps(
            self.grace_period, self.reduction_factor, self.max_iter)
        options = {"max_iter": self.max_iter, "checkpoints": checkpoints,
                   "steps": self.steps, "enable_pruning": enable_pruning}
        if not (enable_pruning and checkpoints):
            return options, None
        return options, {"max_t": self.max_iter,
                         "grace_period": self.grace_period,
                         "reduction_factor": self.reduction_factor}

    def _columns(self, trials):
        return {"steps": _column(trials, "steps"),
                "last_score": _column(trials, "last_score")}


class CVSearch(_Search):
    """Search for the best config of an estimator by cross-validation.

    For data too small to trust the score of a single split. Each trial trains
    its config once per fold, with a plain ``fit``, and its score is the mean
    over the folds. No trial is stopped early. Otherwise like `HoldoutSearch`:
    trials run on Ray, Optuna picks the configs, MLflow records the session, and
    the best config is then trained again on all rows. Use ``best_estimator_``
    to predict.

    Parameters
    ----------
    estimator : estimator or Pipeline
        The model to tune. It stays unfitted. It trains exactly as
        configured, however long that is. LightGBM and XGBoost must have their
        own early stopping off, as a plain ``fit`` gives them no validation
        rows. A class of your own should inherit from sklearn's
        ``BaseEstimator``.
    param_distributions : dict
        Parameter names, such as ``"model__learning_rate"`` for a pipeline's
        stage, and their Optuna distributions. Categorical choices must be
        JSON values or tuples. Relative paths don't work: trials run in
        another folder.
    n_trials : int
        How many configs to try. In ``greedy`` mode, the number of reused
        configs replaces it.
    n_startup_trials : int
        Configs are random until this many trials have ended without failing,
        and guided by earlier results after that.
    scoring : str or callable, optional
        Any sklearn scorer; higher is better. None uses the model's ``score``.
    cv : int, splitter or list
        The folds. Each is scored on its own rows and trained on others.

        - A whole number makes that many folds, without shuffling: stratified
          ones for a classifier with binary or multiclass labels, plain ones
          otherwise. **On rows sorted by time this leaks**, as most folds train
          on later rows than they are scored on: use ``TimeSeriesSplit``.
        - Any sklearn splitter, such as ``GroupKFold(5)`` with ``groups``, or an
          object with a ``split`` method.
        - A list of pairs of arrays of row positions.

        The folds are made once, so all trials share them. A trial trains them
        one after another, so many folds of a slow model take long.
    random_state : int, optional
        Seeds the choice of configs, not the model. A search repeats exactly
        only with ``max_concurrent_trials=1`` and a seeded model, because the
        order in which trials end changes what is tried next. A ``warm`` search
        with the seed of its parent draws the parent's random configs again:
        use None or another seed for new ones.
    resources_per_trial : dict, optional
        What each trial reserves, such as ``{"cpu": 4, "gpu": 1}``. None
        reserves 1 CPU. Where the model's ``n_jobs`` is unset, it uses the
        reserved CPUs. A reserved GPU is used only by a model that is set to,
        such as with ``device="cuda"``.
    max_concurrent_trials : int
        How many trials may run at once.
    verbose : {0, 1, 2}
        How much of Ray's progress to print. 0 prints none, except for trials
        that fail. 1 shows each trial as it starts and ends, or only a status
        table in a notebook, and 2 shows more.
    mlflow_config : MLflowConfig, optional
        Where sessions are recorded.
    ray_config : RayConfig, optional
        Where trials run.
    data_label : str, optional
        A label for the session, such as ``"prod"`` or ``"sample"``.
    mode : {"fresh", "warm", "greedy"}
        What to start from. Earlier configs are trained and scored on the
        current data like any others.

        - ``fresh`` uses no earlier session.
        - ``warm`` tries the best earlier configs first, then searches on,
          guided by them. ``n_trials`` counts both.
        - ``greedy`` trains the best earlier configs only.
    parents : list of str
        Run IDs of earlier sessions, of this class or of `HoldoutSearch`, on the
        MLflow server this search records to: see `find_sessions` and
        ``run_id_``. Every parent's best config comes first, then every second
        best, and so on; among equals, the parent listed first. Only trials that
        completed can be reused.
    n_seeds : int
        The most earlier configs to reuse. Those with a value outside the
        current space are skipped. A parameter they lack takes the estimator's
        own value, which must lie in the space: set it on the estimator.

    Attributes
    ----------
    best_index_ : int
        The position in ``cv_results_`` of the trial that gave ``best_params_``.
    best_params_ : dict
        The config with the highest mean score.
    best_score_ : float
        That mean. As the best of many it is too optimistic: judge the final
        model on rows held back from the search.
    best_estimator_ : estimator
        The best config, trained on all rows. It has no score of its own.
    cv_results_ : dict
        One entry per trial: ``params``, ``mean_test_score``,
        ``std_test_score``, ``rank_test_score``, ``split0_test_score`` and so
        on for every fold, and ``outcome`` (completed or failed). A trial fails
        if any of its folds does, and then all its scores are NaN.
    run_id_ : str
        The session's MLflow run.

    Examples
    --------
    ::

        space = {"max_depth": IntDistribution(2, 20)}
        search = CVSearch(RandomForestClassifier(), space, cv=5)
        search.fit(X, y).best_estimator_.predict(X_new)
    """

    def __init__(self, estimator, param_distributions, *, n_trials=30,
                 n_startup_trials=10, scoring=None, cv=5, random_state=None,
                 resources_per_trial=None, max_concurrent_trials=4, verbose=0,
                 mlflow_config=None, ray_config=None, data_label=None,
                 mode="fresh", parents=(), n_seeds=5):
        self.estimator = estimator
        self.param_distributions = param_distributions
        self.n_trials = n_trials
        self.n_startup_trials = n_startup_trials
        self.scoring = scoring
        self.cv = cv
        self.random_state = random_state
        self.resources_per_trial = resources_per_trial
        self.max_concurrent_trials = max_concurrent_trials
        self.verbose = verbose
        self.mlflow_config = mlflow_config
        self.ray_config = ray_config
        self.data_label = data_label
        self.mode = mode
        self.parents = parents
        self.n_seeds = n_seeds

    def _splits(self, X, y, groups):
        return _folds(self.cv, X, y, groups, is_classifier(self.estimator))

    def _training(self):
        return None, None

    def _columns(self, trials):
        n_folds = max(len(t.fold_scores or ()) for t in trials)
        scores = np.array([t.fold_scores or [np.nan] * n_folds for t in trials])
        return {"std_test_score": scores.std(axis=1),
                **{f"split{i}_test_score": fold
                   for i, fold in enumerate(scores.T)}}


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
    rows = _rows(X, groups)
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
        split = splits[0]
    return _positions(rows, split, f"validation={validation!r}")


def _folds(cv, X, y, groups, classifier):
    """The positions of the training and the validation rows of every fold."""
    rows = _rows(X, groups)
    if groups is not None and (cv is None or isinstance(cv, numbers.Integral)):
        raise ValueError(f"cv={cv!r} ignores groups. Use a splitter such as "
                         "GroupKFold(5)")
    splitter = check_cv(cv, y, classifier=classifier)
    source = f"cv={cv!r}"  # once, as a list of splits makes a long text
    folds = [_positions(rows, split, f"Fold {number} of {source}")
             for number, split in enumerate(splitter.split(X, y, groups))]
    if not folds:
        raise ValueError(f"{source} gives no split")
    return folds


def _rows(X, groups):
    """The position of every row. Checks that ``groups`` has as many labels."""
    rows = np.arange(_num_samples(X))
    if groups is not None and _num_samples(groups) != len(rows):
        raise ValueError(f"groups has {_num_samples(groups)} labels for "
                         f"{len(rows)} rows")
    return rows


def _positions(rows, split, source):
    """Both sides of a split as row positions. ``source`` is for errors."""
    # Also turns masks into positions, and refuses rows that don't exist
    split = [rows[np.asarray(side, dtype=None if len(side) else int)]
             for side in split]
    for name, side in zip(("training", "validation"), split):
        if len(side) == 0:
            raise ValueError(f"{source} leaves no {name} rows")
    return split


def _check_plain_fit(model, y):
    """Refuse LightGBM and XGBoost with their own early stopping on. Models with
    `partial_fit` hold out rows for it themselves."""
    adapter = detect(model, y)
    if isinstance(adapter, Resume):
        refuse_early_stopping(adapter, model, "a plain fit gives it no "
                              "validation rows")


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
    resources = {short.get(name, name): np.asarray(amount).item()
                 for name, amount in (resources or {"cpu": 1}).items()}
    if not any(resources.values()):
        raise ValueError("resources_per_trial must reserve something, got "
                         f"{resources}")
    machines = [{short.get(name, name): amount
                 for name, amount in node["Resources"].items()}
                for node in ray.nodes() if node["Alive"]]
    if not any(all(machine.get(name, 0) >= amount >= 0
                   for name, amount in resources.items())
               for machine in machines):
        raise ValueError(f"No machine in the Ray cluster has {resources} for "
                         "a trial")
    return resources


def _test_score(scorer, model, X, y, name):
    # Copies, as a pipeline's stage may edit its input
    score = float(scorer(model, copy.deepcopy(X), copy.deepcopy(y)))
    if math.isnan(score):
        raise ValueError(f"The test score of {name} is not a number")
    return score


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


def _column(trials, name):
    return np.array([getattr(t, name) for t in trials], dtype=float)


def _results(trials):
    """One entry per trial, in the order they started."""
    scores = _column(trials, "score")
    return {"params": [t.config for t in trials],
            "mean_test_score": scores,
            "rank_test_score": rankdata(-scores, method="min",
                                        nan_policy="omit"),
            "outcome": np.array([t.outcome for t in trials])}
