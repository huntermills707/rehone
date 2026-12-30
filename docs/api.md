# Public API

| Name | For |
|---|---|
| `HoldoutSearch`, `CVSearch` | Searching, with one validation split or cross-validated |
| `challenger`, a method of both searches | Comparing with an incumbent |
| `find_sessions` | Finding earlier sessions to start from |
| `MLflowConfig`, `RayConfig` | Where things run and are stored |
| `Resume`, `check_steps`, `StepTrainingWarning` | Training in steps |

All but the method are imported from `rehone`.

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
    verbose=0,                    # 1 shows Ray's progress, 2 more of it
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

- **Methods:** `fit(X, y, groups=None)` and
  `challenger(X_test, y_test, incumbent=None, min_gain=0.0)`: see
  [Comparing with an incumbent](#comparing-with-an-incumbent).
- **After `fit`:** `best_params_`, `best_score_`, `best_estimator_`,
  `best_index_`, `cv_results_`, `run_id_`. There is no `search.predict`; use `best_estimator_`.
- **`cv_results_`** has one entry per trial: `params`, `mean_test_score` and
  `rank_test_score` as in sklearn, plus `outcome` (`completed`, `pruned` or `failed`),
  `steps` and `last_score`. Only completed trials have a score and a rank. What is unknown
  is NaN, so `steps` holds decimals: 30 epochs are `30.0`.
- **`best_index_`** is the best trial's position in `cv_results_`, such as
  `search.cv_results_["steps"][search.best_index_]`.
- **Following a long search:** by default, `fit` prints where things are stored, a few lines
  as Ray and MLflow start, and then only trials that fail and what your model prints itself.
  LightGBM is quiet with `verbose=-1` on the model. `verbose=1` on the search shows each trial as
  it starts and ends, or in a notebook only a status table. Or look at the session in MLflow,
  where each trial appears when it ends.
- **Threads:** a model whose `n_jobs` is unset uses the CPUs its trial reserved, so one
  by default. That includes the final fit on all rows. Reserve more with
  `resources_per_trial={"cpu": 4}`.
- **From a thread:** call `ray.init()` in the main thread first. Otherwise Ray stops
  when your thread ends.
- **`n_trials` by mode:** `warm` counts the reused configs, so `n_trials=20,
  n_seeds=5` runs up to 5 old ones and fills up with new ones. `greedy` trains the reused configs only, at most
  `n_seeds`, and ignores `n_trials`.
- **`max_iter`** counts trees, epochs or passes over the data. It
  does not apply to a model that gets a plain `fit`. With pruning
  off, that includes models detected through `partial_fit`.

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
  search with `enable_pruning=False`, to have more to choose from. The latter has to be set on
  the search *before* the one that reuses its configs.
- **Short `warm` searches:** configs are random until `n_startup_trials` trials, by default 10,
  have ended, and reused ones count. So a search of 10 trials or fewer tries only random new
  configs. Use more trials, or lower `n_startup_trials`.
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

For data too small to trust the score of a single split. Each trial trains
its config once per fold, and its score is the mean over the folds.

```python
CVSearch(
    estimator,                    # any sklearn-style model or pipeline
    param_distributions,          # {"model__max_depth": Optuna distribution}
    *,
    # Search
    n_trials=30,                  # greedy uses the number of reused configs
    n_startup_trials=10,          # random trials before guided search
    scoring=None,                 # any sklearn scorer; None = the model's own
    cv=5,                         # a number of folds, any splitter, or a list
                                  # of splits (see Folds)
    random_state=None,            # an integer or None
    # Trials
    resources_per_trial=None,     # {"cpu": 2, "gpu": 1}; None = 1 CPU
    max_concurrent_trials=4,
    verbose=0,                    # 1 shows Ray's progress, 2 more of it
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

What it shares with `HoldoutSearch` means the same there. What differs:

- **No training parameters.** Each fold gets one plain `fit`, so there is no `max_iter`,
  `enable_pruning`, `steps`, `grace_period` or `reduction_factor`, and no trial is pruned.
- **`max_iter` has no counterpart.** A model trains exactly as configured: 2000 LightGBM
  trees are 2000 trees, where `HoldoutSearch` stops at 1000 by default. A `partial_fit`
  model uses its own `fit`, not `max_iter` passes. The same config can therefore train
  another length in the two classes, which matters when one is a parent of the other.
- **`cv_results_`** has one entry per trial, named as in sklearn: `params`,
  `mean_test_score`, `std_test_score`, `rank_test_score` and `split0_test_score`,
  `split1_test_score` and so on, plus `outcome` (`completed` or `failed`). There is no
  `steps` or `last_score`. `best_index_` is the best trial's position there too.
- **A fold that fails fails its trial,** which then has no scores at all. The mean of the
  other folds would compare configs on different rows.
- **`best_score_`** is the best mean. `best_estimator_` is that config trained once more on
  all rows. The best mean of many configs is too optimistic: judge the final model on rows
  that you held back from the search.
- **Folds run one after another** within a trial, and up to `max_concurrent_trials` trials
  at once. Slow models with many folds, such as `LeaveOneGroupOut`, therefore take long
  per trial, and none is stopped early.
- **Parents can be sessions of either class,** also mixed, without a warning: a thorough
  `CVSearch` once, then a quick greedy `HoldoutSearch` every month. Configs are ranked
  within their own session, by the mean for a cross-validated one.
- **Turn off early stopping in LightGBM and XGBoost.** It needs validation rows, which a
  plain `fit` doesn't get, so it is an error before the search starts. Models that hold out
  rows themselves, such as `SGDClassifier(early_stopping=True)`, work.
- **A model class of your own** should inherit from sklearn's `BaseEstimator`. sklearn
  needs it to tell whether the model is a classifier, and recent versions refuse a class
  without it.

### Folds

`cv` takes everything sklearn's does:

| You want | `cv=` |
|---|---|
| Five folds (default) | `5`, or another whole number of at least 2 |
| Shuffled folds | `KFold(5, shuffle=True, random_state=0)`, or `StratifiedKFold` for classes |
| Train on the past only | `TimeSeriesSplit(5)`, with the rows sorted by time |
| Whole groups kept together | `GroupKFold(5)`, with `fit(X, y, groups=...)` |
| Random splits | `ShuffleSplit(n_splits=4, test_size=0.2, random_state=0)` |
| Your own rule | Any object with sklearn's `split(X, y, groups)`, or a list of `(train_rows, validation_rows)` |

- **A whole number never shuffles.** It means `StratifiedKFold` for a classifier with
  binary or multiclass labels, and `KFold` otherwise.
- **`cv=5` leaks on rows sorted by time:** most folds train on rows from after the ones they
  are scored on. Use `TimeSeriesSplit`.
- **`groups` with a whole number is an error,** since it would put rows of one group on both
  sides. sklearn only warns.
- **One split is allowed,** such as `ShuffleSplit(n_splits=1)`.
- **The folds are made once per search,** so all trials share them, also when the splitter
  has no `random_state`.
- Index arrays, `groups` and your own class work as under
  [Validation and groups](#validation-and-groups).

## Comparing with an incumbent

```python
search.challenger(X_test, y_test, incumbent=None, min_gain=0.0)
```

Is the new model any better than the one it would replace? `best_score_` can't tell: it
comes from the rows that chose the config, and scores of earlier sessions come from other
data. Both searches therefore score `best_estimator_` and an **incumbent** on the same test
rows, with the search's `scoring`. This only informs: rehone promotes and deploys nothing,
and never writes to a model registry.

| `incumbent` | What `best_estimator_` is compared with |
|---|---|
| Left out | The best config of the parent listed first, trained again on the data passed to `fit` |
| A fitted model | That model as it is, such as the one in production. Nothing is trained |

The result has these fields:

| Field | Meaning |
|---|---|
| `estimator`, `config`, `score` | `best_estimator_`, `best_params_`, and the score on the test rows |
| `incumbent`, `incumbent_score` | The model it was compared with, and its score |
| `gain` | `score` less `incumbent_score`: positive if the new model scored higher |
| `is_better` | Whether the gain is larger than `min_gain` |
| `parent_run_id` | The session the incumbent's config came from. None if you passed a model |

**Test rows**

- **Use rows that neither model has seen.** `best_estimator_` trains on all rows passed to
  `fit`, including the validation rows, so hold the test rows back from `fit`. A production
  model trained on some of the test rows has an unfair advantage too. rehone can't check
  either.
- **Many comparisons on the same test rows** make the winner look too good.

**How much a gain means.** One random forest config, trained with 16 different seeds on 600
rows and scored by accuracy, against itself:

| Test rows | Called better, though the config is the same | 95% of the gains are below |
|---|---|---|
| 100 | 36% | 0.030 |
| 200 | 41% | 0.020 |
| 1000 | 45% | 0.009 |
| 5000 | 51% | 0.005 |

So with `min_gain=0`, `is_better` alone says little. Look at `gain`, or set `min_gain`, in the
units of the scorer, to what is worth a change. A model without a `random_state` adds such
noise to both sides.

**The earlier config**

- **List the session whose config is in use first.** The incumbent is the best config of the
  first parent, its `best_params_`, whether or not you deployed it. If the last comparison was
  won, that session is `search.run_id_`, else the result's `parent_run_id`. `find_sessions`
  gives the newest first, which may have lost its comparison. Note `parent_run_id` before you
  compare again with a model you pass: it is None then, and MLflow holds the latest comparison
  only.
- If the first parent has no completed trial, the next one that has any is used. A parent that
  was interrupted gives the best config it had completed.
- **It is trained like `best_estimator_`:** on all rows passed to `fit`, on Ray, with the same
  resources. So this compares two configs on equal terms, not a new model with an old one. If
  the estimator, `max_iter` or the class of the search has changed since, the incumbent isn't
  quite last month's model: pass that model itself.
- **It keeps its own values,** also outside the current space or no longer searched. A
  parameter it lacks takes the estimator's own value.
- **The same config** as `best_params_` isn't trained again: `incumbent` is then
  `best_estimator_`, the gain 0 and `is_better` false.
- **`incumbent` in the result** is what to deploy if the new model is no better: the earlier
  config, trained on today's data. Pass it back as `incumbent=` to compare on other rows
  without training again.
- **Errors that ask for a model instead:** a fresh search, which has no parents; a parent that
  searched another type of model; a parameter the estimator doesn't accept; and a tuple, list
  or dict that is neither in the space nor set on the estimator, as the trials file doesn't keep
  its exact type.

**What else to know**

- **Without `scoring`,** each model's own `score` is used. To compare with another kind of
  model, set `scoring`, or one side may be an accuracy and the other an R².
- **The search keeps the data passed to `fit`,** as a reference, not a copy. Don't change it in
  place before the comparison. `del search` frees it.
- **A pickle or a copy of the search leaves the data out,** apart from what `best_estimator_` itself
  stores. A restored search can still compare with a model you pass, but can't train the earlier
  config.
- **The comparison is recorded** in the search's MLflow run: the metrics `challenger_score`,
  `incumbent_score` and `challenger_gain`, and the tags `rehone.incumbent` (the parent's run ID,
  or the type of the model you passed), `rehone.min_gain` and `rehone.is_better`. A later
  comparison replaces them.
- Both models are scored in the process that calls `challenger`, not on Ray.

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
- **Files that a model writes** under a relative path don't end up in your folder. The final fit
  has a temporary one, which is deleted with its files. Each trial has a folder of its own in Ray's
  session folder, by default under `/tmp/ray` on the machine it ran on. Ray leaves it there, so
  delete it if large files pile up. Give an absolute path for what you want to keep.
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
find_sessions(mlflow_config=None, data_label=None, estimator=None)   # run IDs, newest first
```

It lists the finished sessions in the experiment that a search with this config would
record to, and writes nothing to it. `artifact_location` is ignored. An experiment that
doesn't exist gives an empty list. Parents are always passed to a search explicitly.

If you search for several models in one experiment, tell their sessions apart:

- **`estimator=model`** lists only sessions that searched the same type of model, whatever its
  settings. A pipeline needs the same stages, by name and type.
- **`data_label="churn"`** lists only sessions with that label, which you gave to the search. You
  need it when the types are the same: the same kind of model for two targets, or skorch nets with
  different modules.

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

## Neural nets

[skorch](https://skorch.readthedocs.io) gives a PyTorch module the interface of sklearn. Both
searches take its nets, also as the last stage of a pipeline. `HoldoutSearch` recognises them and
trains them epoch by epoch, so that poor ones are stopped early.

```python
# my_nets.py
import torch
from torch import nn

class Net(nn.Module):
    def __init__(self, inputs, width=32):
        super().__init__()
        torch.manual_seed(0)          # the same start for every config
        self.layers = nn.Sequential(nn.Linear(inputs, width), nn.ReLU(),
                                    nn.Linear(width, 2), nn.Softmax(dim=-1))

    def forward(self, X):
        return self.layers(X)
```

**A neural net**

```python
from my_nets import Net                           # a file, not this script

net = NeuralNetClassifier(Net, module__inputs=X.shape[1], max_epochs=30,
                          train_split=None, verbose=0)
space = {"lr": FloatDistribution(0.001, 0.5, log=True),
         "module__width": IntDistribution(8, 64)}

search = HoldoutSearch(net, space, grace_period=3)
search.fit(X.astype(np.float32), y)               # y holds whole numbers (int64)
```

**Before the first search**

- **Put the module in a file that can be imported,** such as `my_nets.py` next to your script. The
  same goes for a criterion or optimizer of your own, and for classes that the module uses. skorch
  can't send a net back from Ray's processes if one of these is defined in the script or notebook that
  calls `fit`. Callbacks can stay there. rehone tries that with one config before the first trial, so you get the error right away.
  It doesn't try nets inside other models, such as `OneVsRestClassifier`: those fail after the
  search. With an adapter in `steps` it doesn't try either.
- **torch 2.16** can't load what skorch 1.4.0 saves. The same check finds this. Set
  `torch_load_kwargs={"weights_only": False}` on the net, or use an older torch.
- **Pass a float32 array,** not a DataFrame: `X.to_numpy("float32")`. skorch hands the columns of a
  DataFrame to the module one by one.
- **Check names with `__`,** such as `module__width`. skorch notices a wrong one only when it builds the
  net, so all trials fail with an error that names it, where other models give the error before Ray
  starts.
- **Set `grace_period`.** Its default of 10 epochs is also skorch's default for `max_epochs`, so
  such a net is never pruned. With `max_epochs=30` and `grace_period=3`, trials are compared after
  3, 9 and 27 epochs.
- **Say which rows to train on.** By default, skorch holds back 20% of the rows it gets for a
  validation of its own. rehone scores trials on other rows, so nets usually don't need that.
  `train_split=None` trains on all rows. Otherwise the net trains as configured, `best_estimator_`
  too, and one warning says so. A split with validation data of your own, such as skorch's
  `predefined_split`, gives no warning.
- **Seed the net,** which has no `random_state`: call `torch.manual_seed` in the module's
  `__init__`, as above. Otherwise the same config starts from other weights in every trial and in the
  final fit, and `check_steps` reports a difference.

**Length**

- A net trains `max_epochs` epochs, or `max_iter` if that is lower, with pruning on or off.
  `CVSearch` calls the net's own `fit`, which knows no `max_iter`.
- **In chunks a net is the one that its own `fit` gives,** also with learning-rate schedules and
  other callbacks. Two things differ. Scoring a net between chunks uses some of torch's random
  numbers, so with shuffling or dropout the later draws are others. And a random `train_split`
  chooses new rows for every chunk, so give it a seed:
  `ValidSplit(0.2, random_state=0)`.
- A callback that reads `max_epochs` sees the net's own value, also when `max_iter` is lower.
- **A net with a `fit`, `partial_fit` or `fit_loop` of its own,** in a subclass, is trained by its
  `fit`. It isn't pruned, `max_iter` has no effect on it, and a warning says so.

**Callbacks**

- **`EarlyStopping`** is an error where `HoldoutSearch` trains the net epoch by epoch, as pruning
  and `max_iter` control the length there. Take it out, or turn it off by its name, such as
  `callbacks__es=None`. Any other callback that stops such a net makes its trial fail. In
  `CVSearch`, and for a net with a `fit` of its own, it works, and by default needs a `train_split`.
- **`Checkpoint`** needs `load_best=True` to have an effect on `best_estimator_`, as the
  files of the final fit are deleted. Leave out `dirname`, or make it a relative one: with an
  absolute one, trials overwrite and load each other's weights.

**GPUs.** rehone doesn't place a net. Set `device="cuda"` on it, and reserve a GPU for each trial
with `resources_per_trial={"gpu": 1}`. Without the reservation, all trials share the first GPU.
`best_estimator_` works on a computer without one too.

**Parents.** rehone tells types of models apart by the class of the net, not of its module. Another
module with the same parameter names therefore counts as the same model, without a warning, and
`challenger` trains its config. Name parents of the same network only, or give each network a
subclass of the net.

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

**Compare with last month's config**

```python
result = greedy.challenger(X_test, y_test, min_gain=0.005)
if result.is_better:
    deploy(result.estimator)          # your code
    in_use = greedy.run_id_
else:
    deploy(result.incumbent)          # the earlier config, on today's data
    in_use = result.parent_run_id
# Keep `in_use`, and list it first next month: parents=[in_use, ...]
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

**Thorough once, quick every month**

```python
space = {"max_depth": IntDistribution(2, 20)}
thorough = CVSearch(RandomForestClassifier(), space, n_trials=30).fit(X, y)

quick = HoldoutSearch(RandomForestClassifier(), space, mode="greedy",
                      parents=[thorough.run_id_], n_seeds=3).fit(X_new, y_new)
```

**A library rehone doesn't know**

```python
steps = Resume(length="rounds", argument="previous")
check_steps(OtherBooster(), X, y, steps=steps)
HoldoutSearch(OtherBooster(), space, steps=steps).fit(X, y)
```
