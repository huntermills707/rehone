# Design

## Context

See proposal.md for the motivation and specs/step-training/spec.md for the
behaviour. There is no code yet. The starting points are
`docs/prototypes/resume.py`, which continues LightGBM and XGBoost, and the
template's `stepwise.py` (924 lines) and `check_stepwise` in `testing.py`.

Facts checked for this design, on scikit-learn 1.10, LightGBM 4.7, XGBoost 3.5:

| Finding | Consequence |
|---|---|
| After chunks to 10, 30, 60, the model's `n_estimators` reads 30 | Set it back to the total (D4) |
| Setting it back leaves predictions unchanged, also after pickling | D4 is safe |
| CatBoost's `fit` also has `init_model` | The argument name alone can't identify LightGBM (D3) |
| `XGBRFClassifier.fit` has `xgb_model`, but trains all its trees in one round | Exclude it (D3) |
| LightGBM's `rf` mode fails when continued | Exclude it (D3) |
| LightGBM's DART mode differs when continued, even unsampled. XGBoost's matches | Warn for LightGBM only (D5) |
| LightGBM's `extra_trees`, GOSS and per-node column sampling differ too. `subsample` without `subsample_freq` does nothing | The warning's conditions (D5) |
| Passing `None` for a LightGBM length alias fails | Write the chunk size to the alias instead of clearing it (D5) |
| `sgd.partial_fit` and `mlp.partial_fit` refuse `early_stopping=True` | The early error replaces less clear ones (D6) |

## Goals / Non-Goals

**Goals:**

- About 200 lines of step-training code, without comments, docstrings, blank
  lines and the adapter check. If it goes well past that, stop and rethink.
- One place that decides how a model trains.
- An adapter interface that `add-epoch-training` can use unchanged.

**Non-Goals:**

- Counting trees or epochs inside an arbitrary library.
- Matching uninterrupted training for sampled LightGBM.

## Decisions

### D1. An internal generator hands out checkpoints

`train_steps` lives in `rehone._steps` and is not exported: the search and
epoch-training changes are its first real users and may reshape it.

```python
for checkpoint in train_steps(estimator, X, y, max_iter=300,
                              checkpoints=(10, 30), steps=None,
                              enable_pruning=True):
    checkpoint.estimator  # fitted; a pipeline if one was passed in
    checkpoint.step       # steps trained so far, None if unknown
    checkpoint.complete   # True for the last one
```

The caller scores each estimator and stops by leaving the loop. `train_steps`
checks its arguments and the model right away, then returns the generator, so
errors appear at the call and not on the first iteration. `max_iter` is
required here; its default belongs to the search in the next change.

A `partial_fit` checkpoint is the live model, not a copy, because copying every
model at every checkpoint costs memory for a case nobody has yet. The docstring
says to score it before continuing.

*Alternative:* a callback, as in the template. It needs a stop signal and spreads
the control flow over two functions.

### D2. An adapter has two methods

```python
adapter.full_length(model)                          # int, or None
adapter.fit_to(model, previous, done, step, X, y)   # returns a fitted model
```

`fit_to` trains from `done` to `step` steps in total and must not change
`model`. `Resume` and the internal `partial_fit` adapter implement both, and
`steps=` accepts any object that does. The core computes
`min(full_length, max_iter)`, drops checkpoints at or past it, and loops.

`Resume` is a frozen dataclass: `length`, `argument` and `default_length=None`.
The last one is the length the library uses when the parameter is `None`: 100 for
XGBoost.

*Alternative:* the template's registry of adapter classes, with global state and
seven methods. `steps=` covers the same need without the global state.

### D3. Detection uses parameters, never imports

In order: `steps=`, then `partial_fit`, then the known `fit` arguments, then none.

| Model | Recognised by | Except |
|---|---|---|
| `partial_fit` | The method | A `max_epochs` parameter, as in skorch: one call trains many epochs. `class_weight="balanced"`, which sklearn's `partial_fit` refuses. A classifier with several output columns, whose classes sklearn's models expect in different forms |
| LightGBM | `init_model` in `fit` and a `min_split_gain` parameter | `rf` mode |
| XGBoost | `xgb_model` in `fit` and an `n_estimators` parameter | A class named `XGBRF...` in its ancestry |

A model that is excluded or not recognised gets a plain `fit`, exactly like a
random forest. With `enable_pruning=False`, a detected `partial_fit` model also
gets a plain `fit`, as decided. Boosted models and explicit adapters train to
full length in one `fit_to`.

### D4. `Resume` restores the length

Each chunk is a clone with its length set to `step - done`. After fitting,
`Resume` sets the length on the fitted model to `step`. Otherwise cloning a
finished model, as sklearn tools and our own refit do, would silently train only
the last chunk's trees. A model cut from 500 to 300 trees therefore reads 300.

### D5. LightGBM gets a small subclass of `Resume`

It lives in `_lightgbm.py`, imports nothing from LightGBM, and adds three things:

- **Length aliases.** The template's `ITER_COUNT_ALIASES`, in precedence order.
  The first one set gives the length. Every one that is set receives the chunk
  size, so they cannot disagree.
- **The warning**, only when more than one chunk will run. It triggers on row
  sampling with a frequency, column sampling per tree or node, `extra_trees`,
  GOSS, DART and `use_quantized_grad` (which rounds at random unless
  `stochastic_rounding=False`; found while building), including their common aliases.
- **One more early-stopping name**, `n_iter_no_change`, which LightGBM accepts
  as an alias.

An explicit `Resume("n_estimators", "init_model")` on a LightGBM model skips all
of this: `steps=` always wins.

### D6. Early stopping is refused by name

Before training through a built-in adapter or any `Resume`, the core looks for
`early_stopping_rounds`, `early_stopping_round` and `early_stopping`. A value of
`True` or above zero raises `ValueError`. `n_iter_no_change` is checked for
LightGBM only, because `SGDClassifier` sets it to 5 even with early stopping off.
A user's own adapter object is not checked: it knows its library, we don't.

### D7. Pipelines are split, not subclassed

The pipeline is cloned, its last stage is swapped for a small recorder, and the
pipeline's own `fit` runs once. The recorder keeps the rows and labels the model
would have received. The model trains on those, and each checkpoint is a shallow
copy of the fitted pipeline with the current model as its last stage.

This accepts any sklearn `Pipeline` or subclass, and keeps the user's `memory=`,
which the template's `StepwisePipeline` ignored. Checked with sklearn and
imbalanced-learn: predictions equal the pipeline's own `fit`, wherever the
sampler is.

*Alternative:* fit `pipeline[:-1]` and transform. With an imbalanced-learn
sampler this either fails or loses the resampled labels.

A pipeline whose last stage can't train in steps is cloned and fitted whole.

### D8. Warnings

All use `warnings.warn` with one public category, `StepTrainingWarning`, so
callers can filter them. Each is given at most once per `train_steps` call.
Limiting them to one per search is up to the next change, which runs trials in
separate processes.

| Warning | When |
|---|---|
| Pruning is disabled for this model and `max_iter` has no effect | Plain `fit` with pruning on |
| `max_iter` shortened the model | Own length above `max_iter` |
| Random draws restart at each checkpoint | D5 |

### D9. The check returns a result

`check_steps(estimator, X, y, steps=None, max_iter=30, count=None)` trains once
in three chunks and once in a single `fit_to`, on the same rows. It returns
`predictions_match`, `largest_gap` and `steps_match`. It compares
`predict_proba` where there is one, else `decision_function`, else `predict`,
with a small tolerance relative to the range of the predictions.

`count` is an optional function from a fitted model to its number of steps, such
as `lambda m: m.booster_.num_trees()`. Without it, `steps_match` is `None`: the
core can't count another library's steps and shouldn't pretend to.

*Alternative:* raise on a mismatch, like `check_stepwise`. Sampled LightGBM
mismatches legitimately, so the user has to judge.

### D10. Package layout

```
pyproject.toml            hatchling, Python >=3.11, scikit-learn >=1.6, numpy
src/rehone/__init__.py    public names
src/rehone/_steps.py      train_steps, Resume, partial_fit, detection
src/rehone/_lightgbm.py   the LightGBM adapter
src/rehone/checks.py      check_steps
tests/
```

LightGBM, XGBoost and imbalanced-learn sit in a separate dependency group, so tests can run with
and without them. Tests that need them skip when they are missing.

### Left out of the reference implementation

| Template | Why it is left out |
|---|---|
| Booster view classes | Checkpoints are real models |
| `StepTracker`, best step, patience | Pruning never shortens a model, and early stopping is refused |
| `fit_with_length` | The refit is the same call as the trial |
| Adapter registry | `steps=` is enough |
| `fit_step` protocol on the model | A user's adapter object covers it |
| `StepwisePipeline` | Works with a plain `Pipeline` |
| Thread and GPU handling in adapters | Needs Ray; not part of training in steps |
| Pickle and parameter checks in `check_stepwise` | Pickling matters once Ray ships adapters to trials |

Kept: the alias list, passing all classes to `partial_fit`, treating zero
patience as off, and comparing chunks with one fit.

## Risks / Trade-offs

- **The pruning switch changes `partial_fit` models.** With it on, they train
  `max_iter` passes; with it off, their own `fit` decides → This was the user's
  choice. Say so in the `train_steps` docstring now, and in the search's
  documentation when it exists.
- **Repeated passes are wrong for some models.** Naive Bayes gains nothing and
  loses smoothing → Document turning pruning off for them.
- **LightGBM can add fewer trees than asked** when no leaf can be split → `step`
  counts the rounds asked for. Documented, not detected.
- **A LightGBM alias is missing from our lists** → A missed sampling alias only
  costs the warning. A missed length alias would train the wrong number of trees,
  so a test covers each length alias.
- **Detection by parameter name can break** if a library renames something → The
  model falls back to a plain `fit` with a warning, and `steps=` fixes it without
  a release.
- **Chunks cost 17 to 35% more training time** for boosted trees, as measured in
  the design notes → No chunks run with pruning off.
- **Python 3.11 resolves to older libraries** (scikit-learn 1.9.1, XGBoost 3.2)
  → Test on 3.11 and 3.14.
