# Design

## Context

See proposal.md for the motivation and the specs for behaviour. `HoldoutSearch.fit` does
everything in one method: checks, the split, connecting, recording, running and refitting. Most
of it doesn't depend on how a config is scored. `_trials.Task` already holds what every trial
shares, and a model without steps already reports one score and no step.

Checked with a prototype on Ray:

| Finding | Consequence |
|---|---|
| `run_trials` and its collector work unchanged for a trial that trains five folds and reports once. A list of fold scores survives the report | Only the function that trains one config is new (D2) |
| The fold scores equal those of sklearn's `cross_val_score` | A test can compare with it |
| 12 trials of 5 LightGBM folds take 2.5 s, 4 at a time | Folds in sequence add no overhead of Ray's |
| `train_steps(enable_pruning=False)` still cuts 60 trees to `max_iter=20` | Not usable here: call `fit` directly (D2) |
| sklearn warns, but goes on, when `KFold` gets `groups` | We raise an error for a whole number (D3) |
| `check_cv(5, y, classifier=True)` gives `StratifiedKFold(5)` | sklearn picks the folds |

## Goals / Non-Goals

**Goals:**

- About 120 new lines, without comments, docstrings and blank lines (a guess), and
  a loose guide as before. Moving code to the base class doesn't count.
- A change to recording, modes or locations is made once, for both searches.
- `challenger` can later be added to the base class.

**Non-Goals:**

- A public base class, or one meant for users' own searches.

## Decisions

### D1. A private base class

`_Search(BaseEstimator)` in `search.py` holds `fit` and the checks that both need. Each
subclass has its own `__init__`, since sklearn reads the parameters from its signature, and
fills in four things:

| Step | `HoldoutSearch` | `CVSearch` |
|---|---|---|
| Numbers to check | Also `max_iter`, `grace_period`, `reduction_factor` | The shared ones |
| The splits | Exactly one, from `validation` | One or more, from `cv` |
| How to train | Options for `train_steps`, and arguments for pruning | Neither |
| Columns of `cv_results_` | `steps`, `last_score` | The fold scores and their spread |

*Alternative:* `CVSearch` as a subclass of `HoldoutSearch`. sklearn's `get_params` reads the
signature of the class, so that works, but then a `CVSearch` would be a `HoldoutSearch` to
`isinstance`, and would have to undo its pruning.

*Alternative:* one class that takes `validation` or `cv`. Then half the training parameters
would have no effect, depending on another parameter.

The move is a task of its own, before anything is added, so that the existing tests show that
`HoldoutSearch` stays the same.

### D2. Training one config

`Task` gets `splits`, a list of row positions for training and validation, in place of the two
separate fields. Its `options` for `train_steps` are None for a plain `fit`. `run_trial` then loops
over the splits: configure once, clone per fold, select the rows, fit, score. It reports once: the
mean as `score`, `complete=True`, and the fold scores. A fold's rows are fresh copies, as now, so
a stage may edit them.

A fold that raises ends the trial, and Ray hands over its traceback as for any failed trial. A
fold score that is not a number raises the error that exists already, instead of making the mean
not a number. The error names the fold.

`refit` also calls `fit` directly when `options` is None. `n_jobs` is handled as now.

### D3. Folds

`check_cv(cv, y, classifier=is_classifier(estimator))` makes them, before Ray starts. They are
turned into row positions and checked for empty sides by the code that does so for one split.
`groups` with a whole number for `cv`, or None (sklearn's 5), is an error.

Checking the space before Ray starts needs a config set on a clone of the estimator, nothing
more, as nothing trains in steps.

### D4. Results and recording

`TrialRecord` gets `fold_scores`, None for a holdout search. `cv_results_` takes its columns
from there. The standard deviation is `numpy.std`, as in sklearn.

A trial's run gets the metric `score` at step 0, as for any model without steps. It also gets
the metric `fold_score`, with the number of the fold as its step, so that MLflow shows the folds
as one line, and `score_std`. `trials.json` keeps its format: choosing seeds needs the mean only.

### D5. Modes

`_seeds` doesn't change. It reads a parent's trials without asking for its class, and
`find_sessions` finds both by their tag. Every trial that doesn't fail completes, so a
cross-validated parent leaves more configs to reuse than a pruned one.

### Left out of the reference implementation

| Template | Why it is left out |
|---|---|
| `error_score` | A failed config is always recorded and skipped, as in `HoldoutSearch` |
| `return_train_score` | Nobody asked, and it costs a prediction on the training rows per fold |
| Step-wise and single-fit branches chosen per estimator | The class decides |
| A FIFO scheduler for cross-validation | No scheduler is passed, as with pruning off |

## Risks / Trade-offs

- **`cv=5` leaks on rows sorted by time**, since most folds train on later rows. sklearn does
  the same → Say so in the docstring and the docs, next to `TimeSeriesSplit`.
- **The same model can train another length than in `HoldoutSearch`**, where `max_iter` caps it
  at 1000, and where `partial_fit` models train `max_iter` passes while pruning is on. This matters
  with parents of the other class → Document it.
- **Slow models with many folds**, such as leave-one-group-out, take long per trial, and no trial
  is stopped early → Document it. Folds in parallel can come later without changing the API.
- **The best mean of many configs is too optimistic**, as with any search → One sentence in the
  docs: use rows held back from the search to judge the final model.
- **Moving code to a base class can break `HoldoutSearch`** → A step of its own, checked by
  the existing tests, unchanged.
