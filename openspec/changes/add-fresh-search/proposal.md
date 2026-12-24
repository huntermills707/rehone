# Proposal

## Why

Training in steps works, but nothing uses it yet. This change adds the search
itself: try configs, stop poor ones early, return the best model, and record the
session so that a later one can start from it. It is the first version of rehone
that is useful on its own.

## What Changes

- `HoldoutSearch(estimator, param_distributions, ...)`, with an sklearn-style
  `fit(X, y)`. It runs trials on Ray, picks configs with Optuna, and scores them on
  one train/validation split.
- Pruning, on by default: trials report only at a few pruning steps.
- After the search, the best config is refitted on all rows, as a Ray task with the
  same resources as a trial.
- `MLflowConfig` and `RayConfig` say where things are recorded and run. `fit` prints
  the locations it will use before the first trial.
- Each session is one MLflow run, with a child run per trial and a `trials.json`
  that the next change can read.

### Decisions made for this change

| Question | Decision |
|---|---|
| Rows for `best_estimator_` | All rows passed to `fit`. `best_score_` still comes from the model trained on the training rows only |
| `validation` | Last 20% of the rows, in the order given. **Users can bring their own splitter**: any sklearn splitter or their own class that gives one split, such as `ShuffleSplit(n_splits=1)`, `StratifiedShuffleSplit(n_splits=1)`, `GroupShuffleSplit(n_splits=1)` or `PredefinedSplit`. Also another fraction, or a list with one pair of index arrays |
| `groups` | `fit(X, y, groups=None)`, passed only to the splitter, as in sklearn. Never a feature, never sent to the model |
| Data leakage | The user's responsibility, as with any sklearn splitter. The docs say so in one line and cover only what is specific to rehone |
| `max_iter` | 1000 |
| Random trials before guided search | 10, adjustable with `n_startup_trials`. **This adds a 20th parameter** to the agreed 19 |
| `n_trials` | 30, so that most of a default search can be guided. With several trials at once, guiding starts a few trials after the tenth |
| `grace_period`, `reduction_factor`, `max_concurrent_trials` | 10, 3 and 4, as in the template |
| Pruning steps | `grace_period`, then each `reduction_factor` times the last: 10, 30, 90, 270, 810 |
| `scoring`, `validation` and the estimator with its parameters | Recorded as text with each session, because sessions recorded without them can't be repaired later |
| A trial that fails | Recorded and skipped, with one warning. An error if no trial completes |
| `gamma`, `param_defaults`, `policy` | Left out. The first two only matter for earlier sessions (`add-warm-and-greedy`), the last for promotion |
| Python versions | Ray, Optuna and MLflow install on 3.11 to 3.14 |

### Out of scope

- `mode`, `parents`, `n_seeds` and `find_sessions` (`add-warm-and-greedy`),
  `CVSearch` (`add-cv-search`) and `challenger` (`add-challenger`). Their
  parameters are not accepted yet.
- Logging the fitted model to MLflow. The user has `best_estimator_` and can log it.
- Several validation splits, such as `KFold` or `TimeSeriesSplit`. `CVSearch` takes
  those through `cv`, in `add-cv-search`.
- Sample weights and other extra `fit` arguments.
- Checking GPU placement (`add-epoch-training`). A GPU request is passed to Ray.
- Ray Client addresses (`ray://`), and data fingerprints.
- Being a complete sklearn estimator: no `search.predict`, no nesting in another
  search.

## Capabilities

### New Capabilities

- `holdout-search`: searching for the best config of an estimator on one validation
  split, with pruning, and returning a model trained on all rows.
- `run-locations`: choosing, checking and showing where trials run and where
  sessions are stored.
- `session-recording`: what a search session leaves behind in MLflow.

### Modified Capabilities

None. `step-training` is used as it is.

## Impact

- **Code:** new modules for the search, the trial, the locations and the recording.
  `_steps.py` should not need to change.
- **Public API:** `HoldoutSearch`, `MLflowConfig`, `RayConfig`. `docs/api.md`
  already has the new defaults, `n_startup_trials`, `groups` and the splitter caveats.
- **Dependencies:** `ray[tune]`, `optuna` and `mlflow` become required. This is a
  much heavier install than today's scikit-learn and NumPy.
- **Later changes:** `add-warm-and-greedy` reads `trials.json` and the session's tags,
  and adds its parameters to `HoldoutSearch`.
