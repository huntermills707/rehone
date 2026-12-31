# rehone

Hyperparameter search for small and medium models that you retrain as new data comes in.
Instead of starting from nothing every time, a search can start from the best configs of
earlier ones:

- `fresh`: a new search
- `warm`: retrain the best earlier configs on today's data, then search on
- `greedy`: retrain only the best earlier configs

Afterwards, `challenger` compares the new model with the one it would replace. The interface
follows scikit-learn. Ray Tune runs the trials, Optuna picks the configs and MLflow records them.

```sh
pip install rehone lightgbm
```

LightGBM is only there for the first example. rehone needs Python 3.11 to 3.14, as Ray
doesn't support 3.15 yet.

**[Quick starts and documentation](https://huntermills707.github.io/rehone/):** complete scripts to copy, and the API.

## When to use it

**rehone is for batch retraining.** Every so often, enough new data has come in to train again:
a new month of sales, say, or a new batch of labels. Settings that worked last time are
often still a good start, so rehone records what each search tried, and later searches
train the best of those configs again on the newer data. Only the hyperparameters carry over: every
model is trained from scratch.

It fits well when:

- **You train the same kind of model again and again,** such as LightGBM, XGBoost, an sklearn
  pipeline or a small PyTorch net.
- **The data and the model fit into one worker.** Think laptop or desktop scale: as a rule of thumb,
  up to a few million rows. A worker trains one config, on one machine, with all of its training
  rows in memory.
- **Training once is quick enough to repeat.** A search trains dozens of configs.

**Few big workers or many small ones?** Ray runs the trials side by side, and you choose how to
split the machine. With 8 CPUs, for example:

| Your task | Setting | Workers |
|---|---|---|
| Small data, quick models | `resources_per_trial={"cpu": 1}, max_concurrent_trials=8` | 8 with 1 CPU each |
| Larger data, slower models | `resources_per_trial={"cpu": 4}, max_concurrent_trials=2` | 2 with 4 CPUs each |

Each worker holds its own copy of its training rows, so fewer workers also need less memory.

Use something else when:

- **The data or the model is too big for one machine.** rehone doesn't split either one across
  workers, so it's not for training large language models, for example.
- **The model should learn from every new row,** or continue from its earlier weights. rehone
  retrains in batches, from scratch.
- **You will only search once.** `fresh` does that, but you gain little over using Optuna or Ray Tune
  directly.

If new data arrives but hardly differs from the old, training the same config again is often enough:
see [Which mode?](https://huntermills707.github.io/rehone/which-mode.html).

## What to expect

We retrained two small models every month, on five datasets ([benchmark](https://github.com/huntermills707/rehone/blob/main/benchmarks/README.md)):

- **`greedy` is quick:** it took about 40% of the time of `fresh`. Where the data shifted, its
  models were 4 to 5% worse.
- **`warm` was as good as `fresh`, but hardly faster:** it took 8 to 13% fewer seconds.
- **Comparing the new model with the old one pays:** keeping the better of the two beat both
  always searching and never searching again.

**Not tested:** Ray clusters of several machines, macOS and Windows. The API may still change
before version 1.0; the [changelog](https://github.com/huntermills707/rehone/blob/main/CHANGELOG.md) will say so.

## Searching

```python
from lightgbm import LGBMClassifier
from optuna.distributions import FloatDistribution, IntDistribution
from rehone import HoldoutSearch

space = {"learning_rate": FloatDistribution(0.01, 0.3, log=True),
         "num_leaves": IntDistribution(8, 128)}

search = HoldoutSearch(LGBMClassifier(n_estimators=300), space, n_trials=30)
search.fit(X, y)
search.best_estimator_.predict(X_new)
```

Poor configs are stopped early, and the best one is trained again on all rows. Each
search prints where it runs and records itself in MLflow; by default, all of that is
on your machine.

**Choosing validation rows.** By default, configs are scored on the last 20% of the
rows, in the order given, without shuffling: right for rows sorted by time, wrong for
rows sorted by class. `validation` also takes another fraction or any sklearn splitter
with one split, such as `ShuffleSplit(n_splits=1)` or, for groups,
`GroupShuffleSplit(n_splits=1)`. See
[Validation and groups](https://github.com/huntermills707/rehone/blob/main/docs/api.md#validation-and-groups).

## Retraining

When the data has changed, start from what earlier sessions found:

```python
from rehone import find_sessions

model = LGBMClassifier(n_estimators=300)
parents = find_sessions(estimator=model)[:3]   # run IDs, newest first

# Up to 5 of the best earlier configs, then new ones: 20 in total
warm = HoldoutSearch(model, space, mode="warm", parents=parents, n_seeds=5,
                     n_trials=20)
warm.fit(X_new, y_new)

# Up to 3 of the best earlier configs, nothing else
greedy = HoldoutSearch(model, space, mode="greedy", parents=parents, n_seeds=3)
greedy.fit(X_new, y_new)
```

`find_sessions(estimator=model)` lists the sessions for this type of model. If you train the same
type for several targets, also give each search a `data_label`, and pass it to `find_sessions`.

Earlier configs are trained and scored again on the new data. The search space may have
changed: a config that no longer fits is skipped, and an added parameter takes the
estimator's own value, so set one that lies in the space.

**Pruning** is on for `fresh` and `warm`, where it can also stop an earlier config, and
off for `greedy`. `enable_pruning` overrides this in every mode.

**Only trials that completed can be reused**, and with pruning few do: a search of 30
trials may complete only one or two. A warning says when there are fewer than `n_seeds`.
To have more to choose from, name several parents, or set `enable_pruning=False` on the
searches you want to start from later, which then take longer. A `warm` search of 10 trials
or fewer tries only random new configs next to the earlier ones, so use more.

Without pruning, models that train through `partial_fit`, such as `SGDClassifier`, use
their own `fit`. In `greedy` they may therefore train another number of passes than
before; `enable_pruning=True` avoids that.

See [Starting from earlier sessions](https://github.com/huntermills707/rehone/blob/main/docs/api.md#starting-from-earlier-sessions) for how
configs are chosen.

### Which mode?

rehone doesn't measure drift. Watch your data and the scores of the model in production, then choose:

| Your situation | Use |
|---|---|
| First search, or the data has changed so much that you don't trust earlier configs | `fresh` |
| The data may have drifted, and earlier configs are still a fair start | `warm`: as good as `fresh` in our benchmark, for 9 to 24% less training |
| You need a new model soon | `greedy`: about 40% of the time of `fresh`. Ship it, and let a `warm` or `fresh` search look for a better one |
| The data has hardly changed | `greedy` with `n_seeds=1`: retrains only the best config of the parent listed first, and records the session. A plain `fit` with that config is quicker still, and was hard to beat in the benchmark |

**After any search, compare the new model with the old one:** see
[Comparing with an incumbent](https://github.com/huntermills707/rehone/blob/main/docs/api.md#comparing-with-an-incumbent). In the benchmark, that beat both
always searching and always keeping the first config. Where the data shifted, the first config ended up 8 to
10% worse than a new search, and `greedy` was 4 to 5% worse on average.

These are five datasets and two small models: [benchmarks/README.md](https://github.com/huntermills707/rehone/blob/main/benchmarks/README.md) has the numbers and
their limits.

## Is the new model better?

Hold some rows back from `fit`, and compare the new model with the one it would replace on
those:

```python
result = greedy.challenger(X_test, y_test, min_gain=0.005)
result.gain                          # above 0 if the new model scored higher

# The new model if it gained more than `min_gain`, else the earlier config, also
# trained on today's data
model = result.estimator if result.is_better else result.incumbent
```

By default, the incumbent is the best config of the first parent, so list the session whose
config you use first. To compare with the model in production itself, pass it:
`greedy.challenger(X_test, y_test, incumbent=production_model)`.

**On few test rows the gain is mostly noise:** with 200 rows, a random forest came out ahead of
an equal one 41% of the time, sometimes by 2 points of accuracy. The comparison is recorded in
MLflow; deploying is up to you. See
[Comparing with an incumbent](https://github.com/huntermills707/rehone/blob/main/docs/api.md#comparing-with-an-incumbent).

## Small data

On small data, the score of one split depends a lot on which rows are in it. `CVSearch`
scores every config by cross-validation instead:

```python
from rehone import CVSearch
from sklearn.ensemble import RandomForestClassifier

search = CVSearch(RandomForestClassifier(), {"max_depth": IntDistribution(2, 20)},
                  cv=5, n_trials=30)
search.fit(X, y)
search.cv_results_["std_test_score"]    # how much the scores vary between folds
```

It works like `HoldoutSearch`, in all three modes, and sessions of either class can be
parents of the other. What to know:

- **Rows sorted by time:** a whole number for `cv` trains most folds on later rows than
  they are scored on. Use `cv=TimeSeriesSplit(5)`. For groups, use `cv=GroupKFold(5)`.
- **Length:** models train exactly as configured. In `HoldoutSearch`, `max_iter` caps LightGBM
  and XGBoost at 1000 trees, and with pruning on, models with `partial_fit`, such as
  `SGDClassifier`, train exactly `max_iter` passes. So the same config may train another
  length there.
- **Time:** the folds of a trial run one after another, and nothing is stopped early. Slow
  models with many folds take long.
- **The best score is too optimistic,** as the best of many. Hold back some rows from the
  search, and judge `best_estimator_` on those.

See [CVSearch](https://github.com/huntermills707/rehone/blob/main/docs/api.md#cvsearch).

## Neural nets

PyTorch modules work through [skorch](https://skorch.readthedocs.io), and train epoch by epoch, so
that poor ones are stopped early:

```python
from my_nets import Net             # a PyTorch module, in a file of its own
from skorch import NeuralNetClassifier

net = NeuralNetClassifier(Net, max_epochs=30, train_split=None)
search = HoldoutSearch(net, {"lr": FloatDistribution(0.001, 0.5, log=True)},
                       grace_period=3)
search.fit(X.astype("float32"), y)
```

- **Install** `skorch` and `"torch<2.16"`: skorch 1.4.0 can't load what it saves with torch 2.16
  unless the net is told to.
- **Put the module in a file,** not in the script or notebook that calls `fit`, or the net can't come
  back from Ray's processes. rehone checks that before the first trial.
- **`train_split=None`** trains on all rows. Otherwise skorch holds back 20% of them.
- **Set `grace_period`** lower than the default of 10 epochs.
- **On a GPU:** set `device="cuda"` on the net, and pass `resources_per_trial={"gpu": 1}`.

See [Neural nets](https://github.com/huntermills707/rehone/blob/main/docs/api.md#neural-nets) for seeds, callbacks and early stopping.

## Training in steps

To stop a poor model early, rehone trains it in chunks and scores it in between.
Models with `partial_fit`, LightGBM, XGBoost and skorch nets are recognised automatically.
Anything else gets one plain `fit` and is never stopped early, with a warning.

**Not stopped early yet**, although the model has `partial_fit`:

- `SGDClassifier` and `Perceptron` with `class_weight="balanced"`, which sklearn's
  `partial_fit` refuses. Pass the weights as a dict instead; sklearn's
  `compute_class_weight` gives them. LightGBM is not affected.
- Classifiers with several output columns, except `MLPClassifier`. Ordinary multiclass works.

See the [backlog](https://github.com/huntermills707/rehone/blob/main/docs/backlog.md) for what could change.

**Another library** takes one line, if its `fit` can continue from an earlier
model. Name the parameter for how many steps to train, and the `fit` argument
that takes the earlier model:

```python
from rehone import Resume

steps = Resume(length="rounds", argument="previous")
```

**Try it** with `check_steps`, which trains in chunks and in one go, and compares
the predictions:

```python
from rehone import check_steps

print(check_steps(OtherBooster(), X, y, steps=steps))
```

A library that needs more than this, such as CatBoost, takes a small adapter
object: see [docs/api.md](https://github.com/huntermills707/rehone/blob/main/docs/api.md#training-in-steps).

**LightGBM with random draws** (row or column sampling, `extra_trees`, GOSS, DART
or quantized gradients) gives a different model when trained in chunks, because
LightGBM restarts its draws each time it continues. The same seed and checkpoints
still give the same model. rehone warns about this with `StepTrainingWarning`.
Without random draws, and for XGBoost, chunks match one `fit`. The exception is
anything that depends on the round number, such as a learning-rate callback,
which starts again in each chunk.
