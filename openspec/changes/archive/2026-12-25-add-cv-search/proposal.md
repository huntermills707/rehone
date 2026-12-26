# Proposal

## Why

`HoldoutSearch` scores every config on one split. On small data that score depends a lot
on which rows happen to be in it. Cross-validation uses several splits and averages them,
and also shows how much the score varies.

## What Changes

- A new class, `CVSearch`: like `HoldoutSearch`, but `cv=5` replaces `validation`, and
  there are no training parameters (`max_iter`, `enable_pruning`, `steps`, `grace_period`,
  `reduction_factor`).
- Each trial trains its config once per fold, with a plain `fit`. Its score is the mean over
  the folds.
- `cv_results_` also shows the score of every fold and their spread, and MLflow records
  them.
- All three modes work. A session of either class can be a parent of the other.
- `HoldoutSearch` behaves as before.

### Decisions made for this change

| Question | Decision |
|---|---|
| Folds in parallel? | **No** (user). A trial trains its folds one after another, and several trials run at once |
| One fold fails | **The trial fails** (user), and has no scores. Averaging the other folds would compare configs on different rows. In sklearn such a config has no mean either, but keeps the scores of its other folds |
| Parents of the other class | **Allowed, without a warning** (user). Configs are ranked within their own session and trained again |
| Fold scores | **Every fold and the spread** (user), named as in sklearn |
| Default `cv` | 5, as agreed in `docs/api.md`. Whole numbers mean what they mean in sklearn: stratified folds for a classifier, unshuffled |
| `groups` with a whole number for `cv` | An error, as for a fraction in `HoldoutSearch`. sklearn only warns, and rows of one group would be on both sides |
| One split | Allowed, such as `ShuffleSplit(n_splits=1)`. sklearn allows it too |
| Early stopping of the model's own | Works for models that hold out rows themselves, such as sklearn's. LightGBM and XGBoost need validation rows that a plain `fit` doesn't get, so there it is an error before the search starts, as in `HoldoutSearch` |
| `steps` and `last_score` in `cv_results_` | Left out: nothing trains in steps |

### Out of scope

- Pruning, either within a fold or after each fold. It may come later.
- Folds as Ray jobs of their own.
- Repeating a fold with several seeds, scores on the training rows, several scorers, and
  fit times.
- Nested cross-validation.
- `challenger` (`add-challenger`).

## Capabilities

### New Capabilities

- `cv-search`: searching with cross-validation: the folds, how a config is scored on them,
  and the results.

### Modified Capabilities

- `session-recording`: a session records `cv` instead of `validation`, and a trial of a
  cross-validated search also records its fold scores.
- `session-reuse`: parents of either class, and pruning by mode only where there is pruning.

## Impact

- **Code:** `search.py` gets a private base class that both searches share. Small additions
  to `_trials.py` and `_recording.py`. No new module.
- **Public API:** `CVSearch`. `docs/api.md` already describes it, and gets the details above.
- **Stored data:** `trials.json` doesn't change, so the format stays 1.
- **Dependencies:** none.
