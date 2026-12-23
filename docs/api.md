# Public API

What the finished package looks like to a user. Each change fills in its part; a
change that needs something different updates this page first.

**Decided:** everything here, except values marked `?`, which the change that
adds them settles. Implemented so far: training in steps.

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
    n_trials=?,
    scoring=None,                 # any sklearn scorer; None = the model's own
    validation=?,                 # how to make the one train/validation split
    random_state=None,
    # Training
    max_iter=?,                   # most steps any model may train
    enable_pruning=True,
    steps=None,                   # None = detect; or Resume(...), or an adapter
    grace_period=?,               # steps before a trial can be pruned
    reduction_factor=?,           # how aggressively to prune
    # Trials
    resources_per_trial=None,     # {"cpu": 2, "gpu": 1}; None = 1 CPU
    max_concurrent_trials=?,
    # Where
    mlflow_config=None,
    ray_config=None,
    # Session
    data_label=None,              # e.g. "prod" or "sample"
    # Starting point (add-warm-and-greedy)
    mode="fresh",                 # "fresh", "warm" or "greedy"
    parents=(),                   # run IDs of earlier sessions
    n_seeds=?,                    # how many earlier configs to reuse
)
```

- **Methods:** `fit(X, y)`, and from `add-challenger`,
  `challenger(X_test, y_test, incumbent=None)`.
- **After `fit`:** `best_params_`, `best_score_`, `best_estimator_`,
  `cv_results_`, `run_id_`. There is no `search.predict`; use `best_estimator_`.
- **`n_trials` by mode:** `warm` counts the reused configs, so `n_trials=20,
  n_seeds=5` runs 5 old and 15 new. `greedy` trains exactly `n_seeds` configs, and
  setting `n_trials` with it is an error.
- **`max_iter`** does not apply to a model that gets a plain `fit`. With pruning
  off, that includes models detected through `partial_fit`.

`challenger` returns a result with `estimator`, `config`, `score`,
`incumbent_score`, `is_better` and `parent_run_id`. Without `incumbent`, it
compares against the best earlier config, refitted on the same data. It never
writes to a model registry.

## CVSearch

The same, except that `cv=5` replaces `validation`, and there are no training
parameters (`max_iter`, `enable_pruning`, `steps`, `grace_period`,
`reduction_factor`). Each fold gets one plain `fit`. Pruning on the average over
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
  came from a config, the environment or a default.
- **Explicit wins.** A config field overrides the environment.
- **Conflicts are errors**, raised before anything is recorded. Examples: an
  address that differs from the cluster already connected to, or an
  `artifact_location` that differs from the existing experiment's.
- **Credentials are never config fields.** MLflow and Ray read S3 credentials from
  the environment. rehone reads no env file; load one before starting:
  `uv run --env-file prod.env python train.py`.

## find_sessions

```python
find_sessions(mlflow_config=None, data_label=None)   # run IDs, newest first
```

It only lists. Parents are always passed to a search explicitly.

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

**Compare with production**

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

**Small data, cross-validated**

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
