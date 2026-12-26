# Design

## Context

See proposal.md for the motivation and the specs for behaviour. `_Search.fit` already builds
what training needs: a `Task` with the estimator, the data, the scorer, the training options and
the resources. `_trials.refit(fetch, config, resources)` trains any config on all rows, as a Ray
task. It is what makes `best_estimator_`.

Checked with a prototype:

| Finding | Consequence |
|---|---|
| `refit` with the task kept from `fit` and a config from outside the search's space gives the same model as a plain `fit` | Training the incumbent needs no new code (D1) |
| That also works after `ray.shutdown()`, once `_locations.connect` has run again. A refit takes 1.2 s | `challenger` connects first (D3) |
| MLflow accepts metrics and tags on a finished run, which stays finished. A second value replaces the first. Params can't be changed | Record metrics and tags, not params (D4) |
| sklearn's stand-in scorer for `scoring=None` calls `score` on the model it is given, not on the search's estimator | A foreign incumbent is scored by its own `score` |
| `trials.json` returns `(5, 3)` as `[5, 3]`, but keeps `1` and `1.0` apart | Restore lists and dicts only. Use the rest as recorded (D2) |
| `_within` turns `1` into `1.0` for a float range, and `json_form` calls them equal. A random forest scored 0.783 with `max_features=1` and 0.833 with `1.0` | Neither is used for the incumbent (D2) |
| `LGBMClassifier().get_params()` doesn't list `max_bin`, but `set_params` accepts and keeps it | Let `set_params` decide which names are right (D2) |
| In two of three searches with tied scores and trials at once, the first best trial in `trials.json` was not `best_params_` | Use the `best_params` that the parent's run records (D1) |
| MLflow still returns a deleted run, and refuses to write to it. It stores metrics and tags one after the other | Check the run's state first (D3) |

How much a gain means, for one random forest config trained with 16 different seeds on 600 rows and
scored by accuracy:

| Test rows | Called better, though the config is the same | 95% of the gains are below |
|---|---|---|
| 100 | 36% | 0.030 |
| 200 | 41% | 0.020 |
| 1000 | 45% | 0.009 |
| 5000 | 51% | 0.005 |

So with `min_gain=0`, `is_better` alone says little. The docs show this table.

## Goals / Non-Goals

**Goals:**

- About 90 new lines, without comments, docstrings and blank lines (a guess and a loose guide).
- The incumbent is trained by the code that trains `best_estimator_`, so the two can't drift apart.

**Non-Goals:**

- Working with a search object whose parameters were changed after `fit`. As in sklearn, fit again.

## Decisions

### D1. What the fitted search keeps

At its end, `fit` sets two private attributes next to the results:

- `_task`, the `Task` of the search. It refers to the caller's `X` and `y`, or to
  what `fit` made of a sparse format that can't be indexed.
- `_earlier`, the best config of the first parent as recorded, with its run ID and type of model,
  or None. `fit` has read the parents anyway, so nothing is read again, and a parent deleted since
  doesn't matter.

`__getstate__` returns a copy of the state without `_task`. A copy, since the state is the object's
own `__dict__`: removing it there would take the data from the search in use. `clone` copies
parameters only, so it needs nothing. The scorer isn't kept: `check_scoring` makes it again from
the parameters, also in a restored search.

A parent's best config is the `best_params` recorded in its run, which `read_parents` fetches
already for its tags. So `Parent` gets two fields, for that config and the type of model, and both
default to None. `trials.json` alone can't tell the best of equal scores, as it has the order in
which trials ended. It is used if a run has no readable `best_params`: an interrupted session, or
a config so long that MLflow cut it off. Then the highest score counts, and the first of equal ones.

*Alternative:* read the parents again in `challenger`. That needs MLflow for something already
known, and gives another answer if `parents` was changed.

*Alternative:* copy the data, so that later edits by the caller don't matter. That doubles the
memory. The docs say not to change the data in place before the comparison.

### D2. The incumbent's config

A function in `_seeds.py`, without MLflow or Ray, turns the recorded config into one for
`set_params`:

- A number, text, boolean or None is used as recorded, whatever the space says.
- For a list or dict, the choice in the space with the same JSON form is used, or else the
  estimator's own value if that has it. If neither does, it is an error, since JSON may have
  changed the value.
- `clone(estimator).set_params(**config)` finds names that the estimator doesn't accept. sklearn's
  error names them, and ours adds the advice to pass a model. LightGBM and XGBoost accept every
  name, so a parent with another `rehone.model_type` than the estimator's is an error first.

This differs from choosing configs to reuse on purpose. A seed must lie in the space, and drops
parameters that are no longer searched. The incumbent stands for the model that session gave, so it
keeps them.

Whether it is the same config as the best one is decided on the values of all names that either
has, filled up with the estimator's own. The JSON form, here and for lists and dicts, is
that of `json_form` without turning `1.0` into `1`. It keeps the round trip, without which a dict
with keys above 9 is sorted in another way. At worst that trains once too often. Every value of such a config is in
the space or on the estimator, so it can always be restored first.

### D3. Order of the steps

1. Check `min_gain`, that the search is fitted, and, with sklearn's `indexable`, the numbers of
   rows. That also turns sparse formats that can't be indexed into one that can, as in `fit`.
2. Get the incumbent's config, if one is needed, and compare it with the best one. Errors about
   parents and values that can't be restored come from here, and, if the configs differ, the one
   about a restored search.
3. Read the session's run, which shows that MLflow answers, and that the run isn't deleted. The
   server comes from `mlflow_config` or the environment again, which can be another one in a
   restored search. The error for a missing or deleted run therefore names it, as the one for a missing
   parent does. Other errors of MLflow are passed on, as in `read_parents`.
4. Score `best_estimator_`. Bad test data fails here, before anything is trained.
5. Unless a model was passed or the config is the same: connect to Ray, check that a machine still
   has the resources, and train the incumbent with `held` and `refit`.
6. Score the incumbent, record, return.

Each model gets its own deep copy of the test rows, as a stage may edit them. `_safe_indexing`, as
in the trials, would share the rows of a list or of an array of objects. This doesn't use `_trials`, which imports Ray: a restored search that compares with a passed model
never connects, and Ray must not be imported before `connect` has prepared it. With the same
config, the incumbent is `best_estimator_` and its score is taken over, not computed again.

`fit` ignores `StepTrainingWarning`s in the final fit, and so does this. Ctrl-C ends the training
task, as in `fit`.

### D4. Recording

One `log_batch` on the session's run, after both models have been scored:

- Metrics at step 0: `challenger_score`, `incumbent_score`, `challenger_gain`.
- Tags: `rehone.incumbent` (the parent's run ID, or the model's type through `model_type`),
  `rehone.min_gain` and `rehone.is_better`.

If this fails, the error is raised, as in `fit`. Step 3 makes that unlikely after a long training.

### D5. The result

A frozen dataclass in `search.py`, `Comparison`, with the fields named in the spec.

### Left out of the reference implementation

| Template | Why it is left out |
|---|---|
| Registry, champion alias, locks, conflicts, retries, first promotion | rehone promotes nothing |
| `promotion_margin` on the search | An argument of the comparison: it belongs to the test data, not to the search |
| Training the challenger again | `best_estimator_` is already trained on all rows |
| One seed shared by both fits | Set `random_state` on the estimator; both get it |
| Versions of the test data | `data_label` and the user's own records |

## Risks / Trade-offs

- **The first parent's best config may never have been in use.** A config that lost its comparison
  in February is still February's best, and in March it is the incumbent if that session comes first,
  as in `find_sessions` → The docs and the docstring say to list the session whose config is in use
  first, and how to get its run ID from the result.
- **`is_better` can be mistaken for proof** → The docs and the docstring show how often equal
  configs "win", and name `min_gain`.
- **Test rows that a model has seen favour it.** This holds for rows passed to `fit`, and for a
  production model trained on data that includes the test rows → One sentence each in the docs.
- **Choosing among many comparisons on one test set** makes the winner look too good → One sentence
  in the docs.
- **The data stays in memory** with the search → Documented. `del search` frees it, and a pickle is
  as small as before.
- **The estimator may have changed since the earlier session,** and `max_iter` or the class of the
  search too. Then the incumbent isn't quite last month's model → Documented: pass that model itself.
- **Without `scoring`, two kinds of model may measure different things:** a classifier's accuracy and
  a regressor's R² → One sentence in the docs: set `scoring` to compare with another kind of model.
- **An unseeded model** adds noise to both fits → Same table in the docs.
