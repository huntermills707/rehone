# Proposal

## Why

Every search still starts from nothing, although each session already records what it
learned. This change lets a search start from earlier sessions, which is what rehone is
for: faster retraining when the data changes.

## What Changes

- `HoldoutSearch` gets three parameters: `mode` (`"fresh"`, `"warm"` or `"greedy"`),
  `parents` (run IDs of earlier sessions) and `n_seeds` (how many earlier configs to
  reuse).
- **Warm** tries the best earlier configs first, then searches on, guided by them.
- **Greedy** trains only the best earlier configs.
- Earlier configs are checked against the current search space, so parameters may be
  added, removed or given other ranges between sessions.
- `find_sessions` lists earlier sessions, newest first.
- Each session records its mode, its parents, and which trials came from which parent.
- In greedy mode the number of reused configs replaces `n_trials`. A fresh search behaves
  as before.

### Decisions made for this change

| Question | Decision |
|---|---|
| Does session size count? | **No** (user). A good config is worth exploiting wherever it was found. Configs are ordered by their rank within their session: every parent's best, then every second best, and so on |
| Age discount (`gamma`) | **None in this version** (user), the same as a discount of 1. It must not be a hidden constant. Weights per parent, in the spirit of sklearn's `sample_weight`, can be added later without changing the default |
| Equal ranks | The parent listed first in `parents` goes first. `find_sessions` lists the newest first |
| `param_defaults` | Left out for now (user), with room to add it later. A parameter an earlier config lacks takes the estimator's own value, which is what that session trained with if the estimator hasn't changed. That value must be set and lie in the space: a plain `XGBClassifier()` leaves almost everything unset, so a parameter added there needs a value on the estimator |
| `n_seeds` | 5 |
| Fewer usable configs than `n_seeds` | Use what there is, with a warning that gives both numbers, never silently. Pruning often leaves only a few completed trials |
| `n_trials` in greedy | Overridden by the number of reused configs (user). Not an error, so the default stays 30. A value that is invalid in itself, such as 0, still is |
| A parameter that is no longer searched | Reuse the config with the estimator's own value. Warn only if that differs from the earlier value. A config with no earlier value left is not reused: it would be the estimator's defaults under another name |
| No usable config at all | An error, in both modes. The search doesn't silently become a fresh one |
| Pruning | On by default for fresh and warm, **off by default for greedy** (user), so that every reused config trains to full length and can be reused again. `enable_pruning` therefore defaults to `None`; `True` or `False` applies in every mode. In a warm search, reused configs are pruned like any others |

### Out of scope

- Age discounts and weights for parents, and `param_defaults`. Both may come later.
- Parents that are still running, or whose process was killed outright: their trials file is
  still empty.
- Finding parents automatically: they are always passed explicitly.
- Comparing scores between sessions. They come from different data.
- Telling Optuna the earlier scores, for the same reason. Reused configs are trained again.
- `CVSearch` (`add-cv-search`) and `challenger` (`add-challenger`).
- Parents on another MLflow server than the one the search records to.

## Capabilities

### New Capabilities

- `session-reuse`: finding earlier sessions, choosing configs from them, fitting those to
  the current search space, and starting a search from them.

### Modified Capabilities

- `holdout-search`: the number of trials and the choice of configs depend on the mode.
- `session-recording`: a session also records its mode, parents and reused configs.

## Impact

- **Code:** one new module for choosing configs. Small additions to `search.py`,
  `_trials.py`, `_recording.py` and `_locations.py`.
- **Public API:** three parameters and `find_sessions`. `docs/api.md` changes in three
  places: `enable_pruning` defaults to `None`, greedy trains at most `n_seeds` configs, not exactly that many, and it overrides
  `n_trials` instead of refusing it.
- **Stored data:** `trials.json` keeps format 1, so sessions recorded so far can be parents.
- **Dependencies:** none.
