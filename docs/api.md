# Public API

What the finished package looks like to a user. Each change fills in its part; a
change that needs something different updates this page first.

**Decided:** everything here, except values marked `?`, which the change that
adds them settles. Built so far: training in steps, `HoldoutSearch` with its
two location configs, and `find_sessions`. `challenger` and `CVSearch` don't exist
yet.

| Name | For | Added by |
|---|---|---|
| `Resume`, `check_steps`, `StepTrainingWarning` | Training in steps | `add-step-training` |
| `HoldoutSearch`, `MLflowConfig`, `RayConfig` | Searching | `add-fresh-search` |
| `find_sessions` | Finding parents | `add-warm-and-greedy` |
| `CVSearch` | Cross-validated search | `add-cv-search` |

All are imported from `rehone`. The training loop, `train_steps`, is internal;
reconsider after `add-epoch-training`.

## HoldoutSearch

```python
HoldoutSearch(
    estimator,                    # any sklearn-style model or pipeline
    param_distributions,          # {"model__learning_rate": Optuna distribution}
    *,
    # Search
    n_trials=30,                  # greedy uses the number of reused configs
    n_startup_trials=10,          # random trials before guided search
    scoring=None,                 # any sklearn scorer; None = the model's own
    validation=0.2,               # the last 20% of rows; or any splitter with
                                  # one split (see Validation and groups)
    random_state=None,            # an integer or None
    # Training
    max_iter=1000,                # most steps any model may train
    enable_pruning=None,          # None = on, except in greedy mode
    steps=None,                   # None = detect; or Resume(...), or an adapter
    grace_period=10,              # steps before a trial can be pruned
    reduction_factor=3,           # how aggressively to prune; a whole number
    # Trials
    resources_per_trial=None,     # {"cpu": 2, "gpu": 1}; None = 1 CPU (see below)
    max_concurrent_trials=4,
    # Where
    mlflow_config=None,
    ray_config=None,
    # Session
    data_label=None,              # e.g. "prod" or "sample"
    # Starting point
    mode="fresh",                 # "fresh", "warm" or "greedy"
    parents=(),                   # run IDs of earlier sessions
    n_seeds=5,                    # how many earlier configs to reuse
)
```

- **Methods:** `fit(X, y, groups=None)`, and from `add-challenger`,
  `challenger(X_test, y_test, incumbent=None)`.
- **After `fit`:** `best_params_`, `best_score_`, `best_estimator_`,
  `cv_results_`, `run_id_`. There is no `search.predict`; use `best_estimator_`.
- **`cv_results_`** has one entry per trial: `params`, `mean_test_score` and
  `rank_test_score` as in sklearn, plus `outcome` (`completed`, `pruned` or `failed`),
  `steps` and `last_score`. Only completed trials have a score and a rank.
- **Threads:** a model whose `n_jobs` is unset uses the CPUs its trial reserved, so one
  by default. That includes the final fit on all rows. Reserve more with
  `resources_per_trial={"cpu": 4}`.
- **From a thread:** call `ray.init()` in the main thread first. Otherwise Ray stops
  when your thread ends.
- **`n_trials` by mode:** `warm` counts the reused configs, so `n_trials=20,
  n_seeds=5` runs up to 5 old ones and fills up with new ones. `greedy` trains the reused configs only, at most
  `n_seeds`, and ignores `n_trials`.
- **`max_iter`** does not apply to a model that gets a plain `fit`. With pruning
  off, that includes models detected through `partial_fit`.

`challenger` returns a result with `estimator`, `config`, `score`,
`incumbent_score`, `is_better` and `parent_run_id`. Without `incumbent`, it
compares against the best earlier config, refitted on the same data. It never
writes to a model registry.

### Starting from earlier sessions

| `mode` | Trials | Pruning, unless `enable_pruning` is set |
|---|---|---|
| `fresh` | `n_trials` new configs | On |
| `warm` | Up to `n_seeds` earlier configs, then new ones guided by them, `n_trials` in total | On, also for earlier configs |
| `greedy` | Up to `n_seeds` earlier configs, nothing else | Off, so that each one trains to full length and can be reused again |

Earlier configs are trained and scored on the current data like any others. Their old
scores are only used to rank them.

- **`parents`** is a list of run IDs on the MLflow server the search records to, such as
  `find_sessions` returns or a search's `run_id_`. No other session is used. A session
  that failed or was interrupted works too.
- **Which configs:** only trials that completed. Every parent's best comes first, then
  every second best, and so on, however large the session was. Among equal ranks, the
  parent listed first goes first. The same config is used once.
- **Fewer than `n_seeds`** usable configs give a warning. None at all is an error. With
  pruning, a search of 30 trials may complete only one or two, so name several parents, or
  search with `enable_pruning=False`, to have more to choose from.
- **Outside the current space:** a config with such a value is skipped for the next best,
  with a warning.
- **Added parameters** take the estimator's own value, which must be set and lie in the
  space. If it isn't, no earlier config can be reused. A plain `XGBClassifier()` leaves
  almost everything unset, so when you add `max_depth` to the space, also set it:
  `XGBClassifier(max_depth=6)`.
- **Removed parameters** also take the estimator's own value. A warning names those whose
  earlier value was another one. A config of which nothing is left is not reused.
- **`random_state`** means the same in every mode: the same seed draws the same random
  configs. A `warm` search with its parent's seed therefore tries the parent's random
  configs again, and may train a reused one twice. For new ones, leave it at `None`, or use
  a seed such as `int(time.time())`, which is recorded with the session, so that you can
  repeat the search.
- **Another model type** than the parent's gives a warning.
- **Pruning thins out chains of sessions,** since a pruned trial can't be reused. In
  `warm`, or in `greedy` with `enable_pruning=True`, it can also stop the config that was
  best before.
- **Models detected through `partial_fit`**, such as `SGDClassifier`, train with their own
  `fit` when pruning is off. In `greedy` they can therefore train another number of passes
  than in the parent session. `enable_pruning=True` trains them as before.
- **Don't compare scores** of two sessions on different data.

### Validation and groups

Every trial trains on the same training rows and is scored on the same validation
rows. `validation` chooses them:

| You want | `validation=` |
|---|---|
| The newest rows (default) | `0.2`, or another fraction, with the rows sorted by time |
| A set period, such as the last month | `PredefinedSplit(fold)`, where `fold` is 0 for validation rows and -1 for training rows |
| Random rows | `ShuffleSplit(n_splits=1, test_size=0.2, random_state=0)` |
| Random rows, same class balance | `StratifiedShuffleSplit(n_splits=1, test_size=0.2, random_state=0)` |
| Whole groups kept together | `GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=0)`, with `fit(X, y, groups=...)` |
| Your own rule | Any object with sklearn's `split(X, y, groups)`, or `[(train_rows, validation_rows)]` |

Choosing a split that doesn't leak is up to you, as with any sklearn splitter. What
is specific to rehone:

- **A fraction takes the last rows and never shuffles**, so the row order matters.
- **`groups` only reaches the splitter.** It holds one label per row and is never a
  feature. A fraction with `groups` is an error. Splitters that don't use
  groups ignore them; sklearn's own also warn.
- **Exactly one split.** sklearn's shuffle splitters make 5 or 10 by default, so set
  `n_splits=1`. `KFold`, `GroupKFold` and `TimeSeriesSplit` always make several and are
  an error here: use `CVSearch`.
- **Stratified splits need classes.** They usually fail for a continuous target.
- **Index arrays hold row positions**, not pandas index labels.
- **Your own class** is recorded with its session as text, so give it a `__repr__`.
- **The split is made once per search.** All trials share it. If the splitter has no
  `random_state`, the next search gets different rows, so don't compare their scores.
- **`best_estimator_` trains on every row**, including rows a splitter left out, such
  as a gap between training and validation.

## CVSearch

The same, except that `cv=5` replaces `validation`, and there are no training
parameters (`max_iter`, `enable_pruning`, `steps`, `grace_period`,
`reduction_factor`). `cv` takes everything sklearn's does,
including `GroupKFold` with `fit(X, y, groups=...)` and `TimeSeriesSplit`. Each fold
gets one plain `fit`. Pruning on the average over
folds at the same step would be well defined, and can be added later.

## Where things run and are stored

```python
MLflowConfig(tracking_uri=None, experiment_name=None, artifact_location=None)
RayConfig(address=None, storage_path=None)
```

- **A config says only where.** Anything that can change the search result, such
  as `max_concurrent_trials`, stays on the search.
- Both are frozen dataclasses. A field left as `None` uses MLflow's or Ray's own
  default, and so does leaving out the whole config.
- **Say where things go.** Before the first trial, `fit` prints the MLflow server,
  experiment, artifact location, Ray address and storage path, and whether each
  came from a config, the environment, an existing Ray connection or a default.
- **Explicit wins.** A config field overrides the environment.
- **Conflicts are errors**, raised before anything is recorded. Examples: an
  address that differs from the cluster already connected to, or an
  `artifact_location` that differs from the existing experiment's.
- **Credentials are never config fields.** MLflow and Ray read S3 credentials from
  the environment. rehone reads no env file; load one before starting:
  `uv run --env-file prod.env python train.py`.
- **Don't put a password in `tracking_uri`.** rehone hides it, but MLflow's own errors
  show the address as given. Set `MLFLOW_TRACKING_USERNAME` and
  `MLFLOW_TRACKING_PASSWORD` instead, or use MLflow's `~/.mlflow/credentials` file:
  then the password is in no address and no error.
- **`RayConfig(address="auto")`** means a cluster that exists, as in Ray: the one this
  process is connected to, else `RAY_ADDRESS`, else one on this machine. It is an error if
  there is none. Without an address, Ray looks in the same places, and starts a local
  one if it finds none.
- **Use absolute paths** in an estimator's parameters: Ray runs each trial in a folder
  of its own.
- **`uv run` and Ray.** Under `uv run`, Ray copies the project folder to every worker,
  without files in `.gitignore`. If `prod.env` is ignored, the trials wait forever. rehone
  turns this off when it connects to Ray itself. If your script imports Ray first, put
  `RAY_ENABLE_UV_RUN_RUNTIME_ENV=0` in the env file.
- **Remote clusters** need the same packages as your script. Put large ones, such as
  LightGBM, in the cluster's image, and send your own code as a wheel with Ray's
  `runtime_env`. Connect first; the search uses that connection:

  ```python
  ray.init("auto", runtime_env={"py_modules": ["dist/mymodels-1.0-py3-none-any.whl"]})
  HoldoutSearch(MyModel(), space).fit(X, y)
  ```

  Use the same rehone version on the cluster as in your script: install it in the
  image, or send its wheel too.

## find_sessions

```python
find_sessions(mlflow_config=None, data_label=None)   # run IDs, newest first
```

It lists the finished sessions in the experiment that a search with this config would
record to, and writes nothing to it. `artifact_location` is ignored. An experiment that
doesn't exist gives an empty list. Parents are always passed to a search explicitly.

## Training in steps

```python
Resume(length, argument, default_length=None)
check_steps(estimator, X, y, steps=None, max_iter=30, count=None)
```

- **`Resume`** says how a library continues training. `length` is the model's
  parameter for how many steps to train, and `argument` is `fit`'s name for the
  earlier model. `default_length` is what the library trains when `length` is
  `None`.
- **`check_steps`** trains in chunks and in one go, and returns
  `predictions_match`, `largest_gap` and `steps_match`. `count` is a function from
  a fitted model to its number of steps; without it, `steps_match` is `None`.
- **`StepTrainingWarning`** is the category of every warning about training in
  steps, so they can be filtered.

`steps` also accepts any object with these two methods:

```python
full_length(model)                          # int, or None
fit_to(model, previous, done, step, X, y)   # a model trained to `step` in total
```

CatBoost needs one, because it refuses the change `Resume` makes to a fitted
model. Set `learning_rate`: CatBoost otherwise picks it from the number of
iterations, so each chunk would use a different one. Set the length as
`iterations`, not through another name such as `n_estimators`. A checkpoint's `iterations`
is that of its last chunk, so refit from the original model, not from a clone of
a checkpoint.

```python
class CatBoostSteps:
    def full_length(self, model):
        return model.get_params().get("iterations", 1000)

    def fit_to(self, model, previous, done, step, X, y):
        chunk = clone(model).set_params(iterations=step - done)
        return chunk.fit(X, y, init_model=previous)
```

## Examples

Imports of models and `optuna.distributions` are left out.

**Simplest, all local**

```python
space = {"learning_rate": FloatDistribution(0.01, 0.3, log=True),
         "num_leaves": IntDistribution(8, 128)}

search = HoldoutSearch(LGBMClassifier(n_estimators=300), space, n_trials=30)
search.fit(X, y)
search.best_estimator_.predict(X_new)
```

**Imbalanced data in a pipeline**

```python
pipeline = Pipeline([("scale", StandardScaler()),   # imbalanced-learn's Pipeline
                     ("balance", RandomUnderSampler()),
                     ("model", LGBMClassifier())])
space = {"model__num_leaves": IntDistribution(8, 128)}

HoldoutSearch(pipeline, space, scoring="average_precision").fit(X, y)
```

**One customer never on both sides**

```python
split = GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=0)
search = HoldoutSearch(LGBMClassifier(), space, validation=split)
search.fit(X, y, groups=customer_ids)
```

**Validate on the last month**

```python
last_month = dates >= np.datetime64("2026-12-01")
fold = np.where(last_month, 0, -1)                # 0 = validation, -1 = training
HoldoutSearch(LGBMClassifier(), space, validation=PredefinedSplit(fold)).fit(X, y)
```

**Shared servers and S3**

```python
where = dict(
    mlflow_config=MLflowConfig(tracking_uri="http://mlflow:5000",
                               experiment_name="churn",
                               artifact_location="s3://ml/churn"),
    ray_config=RayConfig(address="auto", storage_path="s3://ml/ray"),
)
HoldoutSearch(pipeline, space, data_label="prod", **where).fit(X, y)
```

**Next month: warm or greedy**

```python
parents = find_sessions(where["mlflow_config"], data_label="prod")[:3]

warm = HoldoutSearch(pipeline, space, mode="warm", parents=parents,
                     n_seeds=5, n_trials=20, **where).fit(X_new, y_new)

greedy = HoldoutSearch(pipeline, space, mode="greedy", parents=parents,
                       n_seeds=3, **where).fit(X_new, y_new)
```

**Compare with production** (not built yet)

```python
result = greedy.challenger(X_test, y_test, incumbent=production_model)
if result.is_better:
    deploy(result.estimator)          # your code
```

**GPU trials**

```python
HoldoutSearch(XGBClassifier(device="cuda"), space,
              resources_per_trial={"cpu": 4, "gpu": 1},
              max_concurrent_trials=2).fit(X, y)
```

**Small data, cross-validated** (not built yet)

```python
CVSearch(RandomForestClassifier(), {"max_depth": IntDistribution(2, 20)},
         cv=5, n_trials=30).fit(X, y)
```

**A library rehone doesn't know**

```python
steps = Resume(length="rounds", argument="previous")
check_steps(OtherBooster(), X, y, steps=steps)
HoldoutSearch(OtherBooster(), space, steps=steps).fit(X, y)
```
