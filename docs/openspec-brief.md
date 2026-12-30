# OpenSpec brief

Input for planning rehone in a new session. Changes 1 to 9 are built, and no
further one is planned. How to release is at the end.

## What we are building

A small public Python package for repeated hyperparameter search on changing
data. Sessions run `fresh`, `warm` (start from earlier configs, then search) or
`greedy` (retrain earlier configs only). **The minimum promise is faster
retraining, not better models.** In the [benchmark](../benchmarks/README.md), `warm` matched
`fresh` within 1% for 9 to 24% less training. `greedy` took about 60% less, and was worse where the data
shifted. Where it didn't clearly shift, training the first config again was hard to beat.

The reference is `../small_ml_hpo` (package `hpo_template`). Read it for
behaviour and tests; port only what a change needs. It has about 4,300 lines of
code and 32 constructor parameters. Avoiding that growth is a goal.

## Fixed constraints

- sklearn-style interface: `fit(X, y)`, `best_params_`, `best_estimator_`,
  `cv_results_`, sklearn scorers, `model__param` names, pipelines.
- Ray Tune, Optuna and MLflow are required. Artifacts can live on S3-style
  storage.
- The core imports no model library. No TensorFlow; Keras only on torch or JAX.
- Parameter names follow the library they mirror (`max_iter`,
  `enable_pruning`). Document clashes instead of renaming.
- Python 3.11 and later.
- Pruning is in the core from the start, one switch, on by default except in `greedy`.
- CPU by default. A GPU is an explicit resource request passed to Ray.
- Parent sessions are named explicitly, never discovered silently.
- No model registry writes and no promotion.

## Changes, in order

| # | Change | Result |
|---|---|---|
| 1 | `add-step-training` | Any estimator trains to its full length, in steps where it can. No Ray, Optuna or MLflow yet |
| 2 | `add-fresh-search` | `HoldoutSearch` on Ray and Optuna, with pruning, recorded in MLflow |
| 3 | `add-warm-and-greedy` | Parents, seed ranking, space compatibility, `find_sessions` |
| 3b | `add-cv-search` | `CVSearch`, without pruning, in all three modes |
| 4 | `add-challenger` | `challenger()` compares against an incumbent and returns the result |
| 5 | `add-epoch-training` | skorch nets train epoch by epoch, and tests that need a GPU |
| 6 | `add-benchmark` | When searching again is worth it, against training the first config again |
| 7 | `add-docs-site` | Four quick starts that are tested as a user runs them, and a site |
| 8 | `prepare-release` | CI, a release workflow, package metadata, pages for users and the checks for 0.1.0 |
| 9 | `smooth-first-use` | Quiet searches, `best_index_`, and `find_sessions` by type of model |

The public API these changes build towards is in [api.md](api.md).

## Change 1: `add-step-training`

**Why first:** pruning needs a score partway through training, and the template
paid for that with about 130 lines of classes imitating fitted models. If this
stays small, so does everything built on it.

**In scope:** package skeleton, detection, `Resume`, `partial_fit`, the plain
`fit` fallback, pipelines, the full-length rule, warnings, and a check users can
run on their own adapter.

**Out of scope:** searching, pruning decisions, tracking, skorch, `warm_start`,
stage caching, pruning a middle pipeline stage.

### Behaviour to specify

1. **Full length** is the smaller of the model's own length and `max_iter`;
   without a length of its own, it is `max_iter`.
   - 100 trees, `max_iter=300`: trains 100.
   - 500 trees, `max_iter=300`: trains 300, counts as fully trained, warns once.
   - `partial_fit` model: `max_iter` passes.
2. **Same length however it trains.** Pruning on or off, trial or refit, the
   length is the same. The length actually trained is reported. **Except**
   models detected through `partial_fit`: with pruning off they use their own
   `fit`, as configured, and their length is reported as unknown.
3. **Choosing how to train**, first match wins: explicit `steps=`,
   epochs for a skorch net (change 5), `partial_fit`, a known `fit` argument
   (`init_model`, `xgb_model`), plain `fit`. `partial_fit` is skipped for other
   models with `max_epochs`, also inside them, and for classifiers with
   `class_weight="balanced"` or several output columns, except `MLPClassifier`.
4. **Every checkpoint is a real fitted estimator** that any sklearn scorer
   accepts. The caller supplies the checkpoints and can stop between them.
5. **A model that can't train in steps** gets one plain `fit` and one warning
   that pruning is disabled. It is not an error. `max_iter` doesn't apply to it,
   and its length is reported as unknown.
6. **LightGBM that draws at random** (row or column sampling, extra trees, GOSS,
   DART, quantized gradients) warns once: its random draws restart
   at each checkpoint, so the result differs from uninterrupted training. The
   refit uses the same checkpoints as the trial.
7. **Pipelines:** earlier stages are fitted once per trial, on training rows
   only; the last stage trains in steps.
8. **Adapter check:** trains in chunks and in one `fit`, and reports whether
   the number of steps and the predictions agree.
9. **A model's own early stopping** is an error, raised before training, when the
   model trains through a built-in adapter or `Resume`: pruning and `max_iter`
   control length. A plain `fit` keeps it.

### Known traps

- `XGBClassifier().n_estimators` is `None`, but XGBoost then trains 100 trees.
  Reading `None` as "no length of its own" would train `max_iter` instead.
- LightGBM has about ten other names for the number of trees
  (`num_iterations`, `max_iter`, ...) that override `n_estimators`. See
  `ITER_COUNT_ALIASES` in the template's `stepwise.py`.
- A model configured with its own early stopping can finish short of full
  length, and restarts its patience in every chunk. Hence rule 9.
- `partial_fit` classifiers need every class label on the first call.
- `max_iter` means total steps in some libraries and "this many more" in
  others. The adapter translates; the core never reads a model's `max_iter`.
- skorch's `partial_fit` trains `max_epochs` epochs per call, so automatic
  `partial_fit` would overtrain it. Change 5 trains it another way.

### Evidence

[prototypes/resume.py](prototypes/resume.py) detects and continues LightGBM and
XGBoost. Over three chunks, both match one `fit` exactly without sampling, and
XGBoost also matches with it. LightGBM with sampling does not, though accuracy
was close (0.849 and 0.848).

### Done when

- LightGBM and XGBoost, unsampled, match one `fit` in tests.
- A made-up library works through one `Resume(...)` line.
- The core passes its tests with neither LightGBM nor XGBoost installed.
- The step-training code stays near 200 lines. If it doesn't, stop and rethink.

## Change 2: `add-fresh-search`

The specs hold the behaviour. What a later change needs to know:

- **`trials.json`** in the session's MLflow run holds the space and every config.
  Its `format` is 1; reject what you can't read. Tuples are lists there, and dict keys
  are strings (`class_weight={0: 1, 1: 5}`), so compare choices in their JSON form and
  use the one from the space. A session that fails or is interrupted has one too.
- **Sessions** are runs with the tag `rehone.session`, whose value is the search's class.
  `rehone.data_label` holds the label.
- **A pruned trial has no score**, only `last_score`. Seeds come from completed trials.
- `best_estimator_` trains on all rows, including the validation rows. A challenger
  therefore needs test data of its own.

### Known traps

- Optuna's TPE sampler counts running trials as random ones by default
  (`constant_liar`), so guided search would start early. rehone turns that off.
- MLflow prints a run's link when the run ends, with the password of the tracking
  address in it. rehone hides that output.
- Ray swallows errors raised in its callbacks, and its Ctrl-C handler stays behind.
- `ray stop` ends every Ray on the machine. Tests must only end their own.

## Change 3: `add-warm-and-greedy`

The specs hold the behaviour. What a later change needs to know:

- **`_seeds.choose`** picks configs without MLflow or Ray, for both searches. It takes the
  values for added parameters as a plain dict.
- **Tags:** `rehone.mode` and `rehone.parents` on the session, and `rehone.parent` on the
  trial of each reused config. A trial is matched by its config, not its position, since
  with several at once a new config can start before the reused ones.
- **`json_form`** is the one way to compare values: tuples and dict keys change in
  `trials.json`. It takes 1 and 1.0 as equal, unless `exact` is set (see change 4).
- `n_trials` and `enable_pruning` are recorded as they applied, not as they were passed.

## Change 3b: `add-cv-search`

The specs hold the behaviour. What a later change needs to know:

- **`_Search`** in `search.py` holds `fit` and everything that doesn't depend on how a config
  is scored. `HoldoutSearch` and `CVSearch` fill in the splits, how to train, and their own
  columns of `cv_results_`. `challenger` is in `_Search` too.
- **`Task.options` is None for a plain `fit`.** Then a trial trains every split in
  `Task.splits`, and the final fit calls the model's own `fit`. The incumbent of a
  comparison is trained that way too.
- **The same config can train another length** in the two classes: `max_iter` applies only to
  `HoldoutSearch`. Parents of the other class are allowed without a warning.
- **`trials.json` is unchanged:** the mean as the score, and unknown steps. Fold scores are
  only in the trials' MLflow runs, as `fold_score` with the fold as its step, and `score_std`.
- **`cv` and `validation` are recorded as text to read,** not to rebuild the splits.

### Known traps

- `cross_val_score` refuses a sparse multilabel `y`, and calls a scorer without `y` when there
  is none. rehone fits and scores the folds itself, with sklearn's private `_safe_split`,
  which also selects the columns of a precomputed kernel.
- LightGBM and XGBoost with early stopping fail in a plain `fit`, for lack of validation rows.
  One config is checked before the search; if only some searched configs turn it on, those
  trials fail.
- Results of sklearn's KMeans differ in the last digit from run to run, so tests can't
  compare them exactly.

## Change 4: `add-challenger`

The specs hold the behaviour. What a later change needs to know:

- **The incumbent is trained by `_trials.refit`,** which also makes `best_estimator_`, with the
  `Task` kept from `fit`. A new way to train must go through it, and then `challenger` needs
  nothing.
- **A fitted search keeps its `Task`, with the training data,** as `_task`. `__getstate__`
  leaves it out of a pickle. Anything else that refers to the data must be left out too.
- **`_earlier`** is the first parent with a completed trial, and its best config. That is the
  `best_params` of its run, as `trials.json` can't tell the best of equal scores. The highest
  score there is used only if the run has none, or MLflow cut it off.
- **`_seeds.restore`** is not `_seeds.choose`: a reused config must lie in the space, and the
  incumbent keeps its own values. Compare its values with `json_form(value, exact=True)`: a
  random forest takes `max_features=1` as one feature and `1.0` as all of them.
- **Metrics and tags, not params:** a finished run accepts new values of the first two, and
  they replace earlier ones. MLflow never changes a param.

### Known traps

- LightGBM and XGBoost accept any parameter name, so the type of model is compared first.
- `LGBMClassifier().get_params()` lists parameters such as `max_bin` only once they are set.
- MLflow still returns a deleted run, and refuses to write to it. Check
  `run.info.lifecycle_stage`.
- `_trials` imports Ray. What a restored search does without Ray must not import it.

## Change 5: `add-epoch-training`

The specs hold the behaviour. What a later change needs to know:

- **`Epochs`** in `_skorch.py` trains nets through skorch's public `fit_loop` and `notify`, not
  `partial_fit`. The core imports neither skorch nor torch: a net is told by its `fit_loop` method
  and `max_epochs`.
- **`adapter.finish(model, fitted, X, y)`** is called once, at full length, if the adapter has it. It is for
  `Epochs` only, and not documented for users.
- **`_trials._run_task`** runs one task with a trial's resources, in a temporary folder, and brings
  back what it pickled. The final fit and the check that a net can be sent back both use it.
- **`Task` holds a clone of the estimator,** so a fitted model doesn't travel with it.
- **`train_steps` stays internal.**

### Running the GPU tests

`tests/test_gpu.py` is skipped where torch sees no GPU, and nobody runs it automatically. **Run it, and
the whole suite, on a computer with two GPUs before a release,** and check that nothing in it was
skipped:

- The group `nets` has a CPU build of torch. On that computer, install a CUDA build below 2.16 instead,
  with skorch, XGBoost and the other test packages.
- `python -m pytest tests/test_gpu.py -rs`. The five tests take about 4 minutes.
- Each test uses one computer. There are none with a Ray cluster of several.

### Known traps

- skorch pickles a net's module, criterion and optimizer by name, also with `cloudpickle`, so one from a script
  can't come back from a Ray process. Test modules are in `tests/toy_nets.py` for that reason.
- skorch 1.4.0 can't load what it saves with torch 2.16.
- During a search, Ray replaces Python's `print`, and callbacks of skorch that hold the original can't
  be pickled after that. Importing rehone turns this off with `RAY_TQDM_PATCH_PRINT=0`.
- A callback may load an earlier epoch when training ends, with its shorter history. So the length of a
  net's history isn't always the epochs it trained.
- A Ray cluster that has ended leaves its address in `ray_current_cluster`, and `ray.init()` then waits
  for it.

## Change 6: `add-benchmark`

Scripts, questions and results are in [benchmarks/](../benchmarks/README.md), outside the package. What a later
change needs to know:

- **Every result holds a hash of the code** of rehone and the benchmark. `run.py` and `analyze.py` refuse to mix
  versions, so a change to rehone means a full new run, about 18 hours.
- **A single seed says little:** differences between arms vary by several % between seeds.

## Change 7: `add-docs-site`

Part of the way to the first release, built between groups 3 and 4 of `prepare-release`. It changed nothing in `src/`. What a later
change needs to know:

- **Each text and example exists once.** The pages in `docs/quickstarts/` include the scripts from `examples/`, and
  "Which mode?" and the benchmark come from `README.md` and `benchmarks/README.md`. "Which mode?" is cut out between two
  headings of `README.md`: rename one, and the build fails.
- **A new script needs a page and a test,** or `tests/test_examples.py` fails. A new page in `docs/` needs a place in a
  menu of `docs/index.md`, or in `exclude_patterns` of `docs/conf.py` if it is internal.
- **Build the site** with `uv run --only-group docs sphinx-build -W docs docs/_build`. `docs.yml` publishes it from
  `main`, but only once the repository is public.
- **What was awkward to use** led to change 9.

## Change 8: `prepare-release`

It changed nothing in `src/`. What a later change needs to know:

- **CI** runs the CPU tests on Python 3.11 and 3.14 with the locked versions, and on 3.11 with the lowest allowed ones,
  Ray 2.55.0 among them. The slowest job takes about 40 of its 60 minutes.
- **A green run can have tested little,** as tests skip when a library is missing. In the job `test`, only the GPU
  tests may be skipped.
- **Links in `README.md` are full addresses,** as PyPI shows it alone. `tests/test_docs.py` checks them.
- **The source distribution lists what goes in,** so a new file at the top is left out until `pyproject.toml` names it.
- **The workflows name a uv version** that the pinned `setup-uv` has a checksum for. Raise both together.

## Change 9: `smooth-first-use`

What the quick starts showed to be awkward, built before 0.1.0 was published. What a later change needs to know:

- **`verbose` is Ray's level.** Ray prints trials that fail at every level. In a notebook and through Ray Client it
  uses an older display, where the levels mean something else. Tests that look for Ray's lines need `verbose=1`.
- **`find_sessions(estimator=...)`** compares `_recording.model_type` with the tag `rehone.model_type`. Change how one
  is written, and earlier sessions are no longer found.

## Before every release

1. Update the lock file (`uv lock --upgrade`), and set the version and `CHANGELOG.md`.
2. Run the whole suite and the GPU tests on a computer with two GPUs (see change 5).
3. Install the wheel in a new environment outside the repository, with a Python that Ray has wheels for, and run a
   quick start there.
4. Wait for CI on that commit, then tag it `v` and the version. `release.yml` publishes it to PyPI.

The first release needs more, such as making the repository public: see "Workflow follow-up" in
`openspec/changes/archive/2026-12-29-prepare-release/tasks.md`. Possible improvements are in the [backlog](backlog.md).
