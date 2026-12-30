# Design notes

Why rehone is shaped the way it is: working notes, December 2026. rehone grows
out of a template, `hpo_template`, in the sister directory `../small_ml_hpo`.
"The template" and "today" below mean that code. Items are marked **Decided**, **Proposed** (suggested, not yet agreed)
or **Open**.

## Purpose

Repeated hyperparameter searches on data that keeps changing. Each session can
start from what earlier sessions learned:

- `fresh`: a new search.
- `warm`: re-evaluate the best earlier configs on today's data, then search on.
- `greedy`: retrain only the best earlier configs.

Configs carry over; model weights and old scores do not, because scores from
different data are not comparable.

### First benchmark: no accuracy gain

`benchmarks/drift_benchmark.py` in the template's directory (uncommitted,
raw data in `benchmarks/results/`): 3 drifting datasets, 8 later snapshots, 10
seeds, LightGBM, the template's pruning and best-round behaviour. The
main comparison was fixed in advance: `warm` (all history) against the better
of two `fresh` setups, 10 trials each, on later unseen data.

**Result: a tie, -0.01% of the default model's loss (95% interval -0.71 to
+0.65).** At 10 trials:

| Arm | Loss vs LightGBM defaults, bike / electricity / synthetic | Boosting rounds per session |
|---|---|---|
| `fresh` (better setup) | 0.985 / 0.960 / 1.007 | 720 |
| `warm`, all history | 0.987 / 0.970 / 0.995 | 463 |
| `greedy`, 3 configs | 0.988 / 0.966 / 1.007 | 336 |
| First config kept, retrained | 0.984 / 0.948 / 1.014 | 132 |

- At 5 trials `warm` and `greedy` were slightly worse than `fresh`; at 20, tied.
- `warm` won on the synthetic data at 10 trials (-1.19%), but not at 5 or 20.
- `warm` was no better later on, when it had more history.
- The gain seen is compute: similar loss for about a third fewer rounds. Simply
  retraining the first config was as good, and cheaper still.
- **Limit:** tuning itself barely mattered here. 60 fresh trials beat the
  defaults by only 1 to 2.5%, so there was little for any mode to win.
- The intervals cover search luck, not the choice of datasets.

**Decided: build it.** The minimum promise is faster retraining, not better
models. The next benchmark runs on the finished, or nearly finished, library,
on data where tuning matters, and includes "retrain the last config" as a
baseline: that is the one to beat on speed and on noticing when a config has
gone stale.

### Second benchmark: when searching again is worth it

`benchmarks/` in this repository, December 2026: 5 datasets, LightGBM and a small net, 8 later months, 30
seeds, with the questions fixed in advance. Numbers and limits are in
[benchmarks/README.md](../benchmarks/README.md).

- **Synthetic data made to shift:** in the last three months, `warm` had 6.4% (LightGBM) and 8.7% (net) less loss
  than the first config trained again.
- **The other four datasets:** undecided for LightGBM, and 1.6% more loss for the net. Retraining is enough there.
- **`warm` against `fresh`:** the same within 1%, for 76% and 91% of the training. The saving is smaller than
  in the first benchmark.
- **`greedy` against `fresh`:** within 1% is undecided, for 41% and 34% of the training. It falls behind when data shifts.
- **`challenger` between `warm` and the first config** beat always using either.

**Decided:** rehone doesn't measure drift. The user does, and chooses the mode. `greedy` is also for getting a new
model out quickly while a longer search runs.

## Scope

- **Decided:** public package, new repository, fresh OpenSpec. The template is
  the reference.
- **Decided:** Ray, MLflow and S3-style storage are fair requirements.
- **Decided:** independent of the model library. LightGBM was only the easy
  path to pruning.
- **Decided:** pruning stays.
- **Proposed:** port the good modules with their tests instead of rewriting.

| Port | Use as reference | Leave behind |
|---|---|---|
| Seed ranking (`seeds.py`) | MLflow recording | Promotion |
| Search-space compatibility (`space.py`) | Ray and Optuna wiring | Library adapters, GPU placement |
| Data fingerprint (`data.py`) | Kubernetes and remote-test scripts | Storage backends, old-format support |

For scale: the template's `src` holds about 4,300 lines of code without comments and
docstrings. Seeds and space are about 370 of them, promotion about 450. A
first version might be 1,000 to 2,000 lines (a guess).

**Decided:** Python 3.11 and later; no model library is a dependency. Ray 2.55
and later: CI runs the suite with the lowest allowed versions and with the locked ones.

## API

**Decided:** keep the sklearn-style interface.

```python
search = HoldoutSearch(
    pipeline,
    param_distributions,
    steps=None,                  # optional: how to train in steps, if not detected
    enable_pruning=None,         # the one switch; None = on, except in greedy
    mode="warm", parents=[last_run],
    n_trials=50,
)
search.fit(X_train, y_train)
search.challenger(X_test, y_test)
```

- **Keep:** `fit(X, y)`, `best_params_`, `best_estimator_`, `cv_results_`,
  pipelines, sklearn scorers, `model__learning_rate` names. The estimator also
  tells a warm start whether the model has changed.
- **Decided:** 21 constructor parameters instead of 32, with the MLflow and Ray
  locations in two config objects. See [api.md](api.md).
- **Decided:** no `policy` parameter, as it was for promotion. `gamma` and
  `param_defaults` were left out of `add-warm-and-greedy`; see the
  [backlog](backlog.md).
- **Decided:** don't aim to be a complete sklearn estimator (for example,
  nested inside another search).

### Pruning

**Decided:** one switch on the search, on by default except in `greedy`, where every
reused config trains to full length so that it can be reused again. It covers every model
that can train in steps, boosted trees included, because a user's model may be
slow. Anyone worried that pruning is unfair to low learning rates turns it off
for the whole search.

**Decided:** pruning discards trials; it never shortens a model. 100 trees means
100, unless `max_iter` is lower (below). A surviving trial trains to its full length, is scored there, and is
refitted at that length. To tune the length, search over it. Today the refit uses the best step instead.

| Estimator | How it trains in steps |
|---|---|
| Has `partial_fit` | One pass at a time, automatic, with a few exceptions (rule 3 of the brief). With pruning off, its own `fit` |
| skorch nets | One epoch at a time, automatic (below) |
| Other neural nets | A `steps` adapter of your own |
| LightGBM, XGBoost | In chunks between pruning checkpoints, automatic (below) |
| A library we don't know | One line naming how it continues (below) |
| Anything else | It doesn't: trained once, never pruned |

**Boosted trees in chunks (decided, built).** A scorer needs a fitted estimator, but
in the middle of a boosted `fit` only the raw booster exists; the template has
about 130 lines of view classes to imitate one. Continuing from a real model at
each checkpoint (`init_model` / `xgb_model`) needs none. One 11-line hook for
both libraries, on 4,000 rows:

- XGBoost, and LightGBM without sampling: same predictions as one full `fit`.
- LightGBM with row and column sampling: a different random draw, close scores.
  The same goes for extra trees, GOSS, DART and quantized gradients.
  XGBoost with sampling was unaffected.
- 17 to 35% more training time. With pruning off, use one plain `fit`.

Checkpoints are only where pruning decides, so their spacing no longer affects
the final model.

**Decided:** tell the user about the sampling difference. Pruning pauses
training, and LightGBM restarts its random draws when it resumes, so the model
is not the one an uninterrupted `fit` would give. That is the user's choice:
document it and warn once. The warning belongs in the LightGBM hook, since the
core knows no library's parameters. The refit goes through the same chunks, so
the final model is trained the way its trial was.

**Neural nets (decided, built).** skorch nets are recognised like LightGBM and XGBoost. An adapter
for users to copy would leave nets silently unpruned.

- **Through `fit_loop`, not `partial_fit`,** which tells the callbacks each time that training begins:
  `ReduceLROnPlateau` then forgets its history. In chunks, a net is the one that its own `fit` gives,
  apart from random draws.
- **A net that holds rows back,** as skorch does by default, trains as configured, with one warning.
- **A net is sent back from Ray once before the first trial.** skorch pickles classes by name, so one
  from a script or notebook would otherwise fail in the final fit, after all trials.
- **The final fit runs in a temporary folder,** for all models: skorch's `Checkpoint` replaced files of
  the user's.
- **rehone places no net on a GPU.** `device="cuda"` is the user's to set, and the reservation is Ray's.

**Decided:** a model that can't train in steps is trained with a plain `fit`,
never pruned, with one warning per search that pruning is disabled. `max_iter`
doesn't apply to it: it trains as configured, and its length is reported as
unknown. In the template this is an error.

**Decided:** a model's own early stopping is an error when the model trains
through a built-in adapter or `Resume`, because pruning and `max_iter` control
length. A plain `fit` keeps it.

**Decided:** support models whose `fit` can continue from an earlier model.
Known ones are recognised by their parameters, without importing the library. A
lean adapter covers the rest, so a renamed argument or a new library needs one
line from the user, not a release:

```python
HoldoutSearch(..., steps=Resume(length="n_estimators", argument="init_model"))
```

`length` is the model's parameter for how many steps to train; `argument` is
`fit`'s name for the earlier model.

**Decided: one meaning for `max_iter`.** On the search it is always the total
number of steps, in the model's own unit (trees, epochs, passes). Libraries
disagree about their own parameters, so the adapter translates and the core
never interprets a model's `max_iter`. We ship adapters for a few common
libraries; users cover the rest with parameters or their own adapter.

**Decided: `warm_start` is not supported at first.** Trained by asking for 10,
then 30, then 60, sklearn models end up with:

| Model | Steps trained | |
|---|---|---|
| Gradient boosting, random forest, extra trees, bagging | 10, 30, 60 | Adds the missing trees |
| Histogram boosting (`max_iter`) | 10, 30, 60 | Adds the missing trees |
| `MLPClassifier` (`max_iter`) | 10, **40, 100** | Trains that many more |

Random forest and histogram boosting also accept a changed `max_depth` on
resume without complaint. The tree models get a plain `fit` and the warning that
pruning is disabled; the MLP uses its `partial_fit`.

First version:

| Model | Continues through | Three chunks against one `fit`, no sampling |
|---|---|---|
| LightGBM | `init_model` | Identical predictions |
| XGBoost | `xgb_model` | Identical predictions |
| Any with `partial_fit` | `partial_fit` | Same passes, same model |
| skorch nets | `fit_loop` | Same predictions |

**Decided: `max_iter` helps define "fully trained".** Setting `max_iter=300`
asks for at most 300 steps, so a model configured for 500 is fully trained at
300 and can be a challenger. Full length is the smaller of the model's own
length and `max_iter`; without a length of its own, it is `max_iter`. This covers
models trained in steps or through an adapter, not those that get a plain `fit`.

To keep that consistent:

- **Decided:** it applies with pruning off too, so the switch doesn't change
  model size. The exception is a model detected through `partial_fit`, which uses
  its own `fit` with pruning off.
- **Decided:** training reports the length actually trained, and warns when
  `max_iter` shortens a model.
- **Decided:** the refit uses the same full length and pruning steps as the trial.
  **Decided:** so does the incumbent of a comparison.
- **Decided:** record the length actually trained, not only the configured 500,
  and warn once when a searched length exceeds `max_iter`. In a search over
  100 to 500 trees, everything above 300 is the same model.

An explicit `steps` always wins over detection. **Decided:** `check_steps` lets
users check their adapter: chunks against one `fit`, as above.

The core never imports a model library. GPUs are a resource request passed to
Ray, and the user's estimator or hook places its own model.

### Choosing parents

- **Decided:** parents are named explicitly, which keeps development runs on
  sample data apart from real ones.
- **Decided:** `find_sessions(mlflow_config, data_label=..., estimator=...)` returns run IDs.
- **Decided:** session size doesn't count, so the best of a 4-trial session ranks as
  high as the best of a 200-trial session. A good config is worth using wherever it
  was found, and a poor session can be left out of `parents`.
- **Decided:** configs are ordered by their rank within their session. The parent listed
  first settles equal ranks. No discount for age.
- **Decided:** each earlier config is checked against the current space by itself.
  A parameter it lacks takes the estimator's own value.
- **Decided:** no usable config is an error. A search never silently becomes a fresh one.

## Challenger instead of promotion

**Decided:** promotion is dropped in its current form.
**Decided:** only fully trained models are compared. Partly trained ones
are scored for pruning and never leave the trial.
**Decided:** the library returns a comparison and never writes to a model
registry.

```python
result = search.challenger(X_test, y_test, incumbent=None, min_gain=0.0)
# .estimator .config .score .incumbent .incumbent_score .gain .is_better
# .parent_run_id
```

- By default the incumbent is the best config of the parent listed first, refitted on the same
  training data. Both models are scored on the same test data.
- `incumbent=` accepts a fitted model, such as the one in production, so no
  adapter is needed.
- This removes aliases, locks, conflict handling and retries.
- The best config of the first parent listed is already the top-ranked seed, so a
  warm or greedy session usually retrains the incumbent anyway. It can still be missing:
  outside the current search space, or pruned in a warm session.
- **Decided:** a gain above `min_gain`, by default 0, counts as better, in the scorer's units.
  The result also holds the gain itself, since rehone informs and doesn't promote. With 200
  test rows and other seeds, a random forest config beats itself by up to 0.020 of accuracy in
  95% of cases: the table is in [api.md](api.md#comparing-with-an-incumbent).
- **Decided:** the incumbent stands for the model that the earlier session gave. It keeps its
  own values, also outside the current space, and what can't be restored exactly is an error.
- **Decided:** the search keeps its training data for this, but not in a pickle.
- **Decided:** the comparison is recorded in the session's run, and a later one replaces it.

## Pipelines

- **Decided:** multi-stage pipelines are supported. By convention the last
  stage is the one trained step by step.
- Earlier stages are fitted on training rows only: once per trial in `HoldoutSearch`, once
  per fold in `CVSearch`.
- **Proposed:** no pruning of a middle stage. Wrap that stage and everything
  after it as one custom final stage.

## Caching earlier stages

**Proposed:** off by default, documented, nothing built in version one.

Caching only pays for a slow stage with few distinct settings. A continuous
setting almost always misses. For cheap stages it gains nothing: a standard
scaler on 5,000 rows took 1.7 ms to compute and 1.5 ms to load from local disk.

sklearn's own cache already works on a nested pipeline. In a check with 6
trials and 2 distinct settings, the slow stage was fitted 2 times instead of 6:

```python
Pipeline([
    ("prep", Pipeline(
        # sklearn never caches the last step, hence "passthrough"
        [("embed", SlowEmbedding()), ("end", "passthrough")],
        memory="/local/cache",
    )),
    ("model", LGBMRegressor()),
])
```

The check used the template's `StepwisePipeline`, which ignores its own
`memory=` argument.

`memory` is a path that each trial opens on its own machine:

| The path is | Shared by |
|---|---|
| A local disk | Trials on that node |
| Inside a Kubernetes pod | Trials in that pod, until it goes |
| A `hostPath` volume | Pods on that node |
| NFS or a `ReadWriteMany` volume | The cluster |

- Per node is usually enough: at most about (nodes x distinct settings) fits.
- There is no useful per-worker cache, since each trial is a new process.
- It is not S3, never cleans itself up, and holds pickles, so only trusted jobs
  should write to it. Trials that start together can duplicate work.
- **Later, if needed:** `cache=["embed"]` through Ray's object store. Each
  setting is computed once, other trials wait for it, and it disappears with
  the session.
- The stage must be able to transform new rows. sklearn's t-SNE cannot; UMAP
  and kernel PCA can.

## Searching

**Decided** in `add-fresh-search`:

- **Validation:** the last 20% of the rows, in the order given, or any splitter with
  one split. Avoiding leakage is the user's job, as in sklearn.
- **Pruning steps:** `grace_period`, then each `reduction_factor` times the last: 10, 30,
  90, 270, 810. Trials report only there and at full length.
- **Random start:** 10 trials (`n_startup_trials`) of 30 (`n_trials`).
- **The best config** is refitted on all rows, as a Ray task with a trial's resources.
  `best_score_` still comes from the model trained on the training rows only.
- **Failed trials** are recorded and skipped, with one warning.
- **Overhead:** 12 trials, 4 at a time, take 2.4 s, or 0.8 s per trial and slot. The
  final fit adds about 1.3 s, mostly to start a process.
- **Python:** Ray, Optuna and MLflow install on 3.11 to 3.14.

## Cross-validation

**Decided** in `add-cv-search`:

- **A class of its own, `CVSearch`,** next to `HoldoutSearch`, with a private base class for
  what they share. One class with both `validation` and `cv` would have parameters that do
  nothing, depending on another one.
- **One plain `fit` per fold, no pruning.** A trial's score is the mean over its folds.
- **Folds run one after another,** and several trials at once. 12 trials of 5 LightGBM folds
  take 2.5 s, 4 at a time.
- **A fold that fails fails the trial.** The mean of the others would compare configs on
  different rows.
- **`groups` with a whole number for `cv` is an error,** where sklearn only warns.
- **Sessions of either class can be parents of both,** without a warning: configs are ranked
  within their own session and trained again.
- Pruning between folds, and folds in parallel, are in the [backlog](backlog.md).

## Lessons from the template

- **Report less often.** With small data a trial took 19 to 27 s through Ray,
  against about 0.6 s in process. Every boosting round was reported to Ray and
  logged to MLflow (about 1,000 metric rows per trial). Report only at pruning
  checkpoints.
- **Refit as a Ray task** with the trial's resources. Refitting on the driver
  is what needed most of the special GPU handling.
- **Check the startup default.** `n_startup_trials` defaults to 0, so guided
  search starts without any random trials.
- **Run the cluster tests.** The Kubernetes tests run only by hand, and a
  broken one went unnoticed. `deploy/kind/test-remote.sh` runs them all with
  one command.

## Order of work

**Decided:** pruning is part of the core, not a later addition. It is a main
reason for using Ray and Optuna.

The sequence of changes is in [openspec-brief.md](openspec-brief.md).
