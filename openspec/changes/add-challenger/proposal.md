# Proposal

## Why

After retraining, the question is whether the new model is any better than what it would
replace. `best_score_` can't answer that: it comes from the rows that chose the config, and
scores of earlier sessions come from other data. Both models must be scored on the same new
rows.

## What Changes

- Both searches get a method, `challenger(X_test, y_test, incumbent=None, min_gain=0.0)`. It
  scores `best_estimator_` and an incumbent on test data that the search never saw, and
  returns both scores and the gain.
- Without `incumbent`, the best config of the first parent is trained again on the data that
  was passed to `fit`, in the same way as `best_estimator_`. So this compares configs on equal
  terms, not a new model with one trained on older data.
- `incumbent` takes a fitted model instead, such as the one in production.
- The comparison is recorded in the search's MLflow run.
- A fitted search keeps a reference to its training data, but leaves it out when pickled.

It gives information and decides nothing: no promotion, no registry, no deployment.

### Decisions made for this change

| Question | Decision |
|---|---|
| Where does the training data come from? | **The search keeps what `fit` was given** (user), but not in a pickle. A restored search can still compare with a model passed as `incumbent` |
| What counts as better? | **A gain above `min_gain`, by default 0** (user), in the scorer's units. The result also reports **the gain itself** (user), as rehone produces challengers and is no promotion process |
| Which earlier config? | **The best one of the parent listed first** (user). If that parent has no completed trial, the next one, as when choosing configs to reuse |
| Is it recorded? | **Yes, in the search's own MLflow run** (user). A second comparison replaces the first |
| Is that what is in use now? | Only if the first parent is the session whose config was deployed. Its best config is what that session proposed, and may have lost its own comparison. The docs say to list that session first: `search.run_id_` if the last comparison was won, else its `parent_run_id` |
| The first parent searched another type of model | An error, which says to pass a model. LightGBM and XGBoost accept any parameter name, so its config would otherwise be trained without complaint |
| Must the earlier config lie in the current space? | No. The space says what to try next, not what ran last month. Its values are set on the current estimator |
| Equal scores in a session | The trial that ended first is the best, in `best_params_` too. Until now `fit` took the one that started first, but sessions are recorded in the order trials ended, so a parent's best could not be told from its record |
| The best config is that same earlier config | Nothing is trained: the result is a gain of 0, and not better |
| Does the result hold the incumbent model? | Yes, as `incumbent`. It is the earlier config trained on today's data, which is what to deploy if the challenger is no better. It can also be passed back as `incumbent=`, to compare on other test rows without training again |
| A fresh search without `incumbent` | An error: it has no parents |

### Out of scope

- Registering, promoting or deploying a model.
- Intervals or significance tests for the gain. The docs show how large the noise is.
- Several incumbents, or several test sets, in one call.
- Checking that the test rows are new. rehone can't tell.
- Scoring on Ray: both models are scored in the calling process, like any use of
  `best_estimator_`.

## Capabilities

### New Capabilities

- `challenger`: comparing a search's best model with an incumbent on test data.

### Modified Capabilities

- `session-recording`: a session also holds its latest comparison.
- `holdout-search`, `cv-search`: which config is the best among equal scores.

## Impact

- **Code:** a method on the shared base class in `search.py`, and small additions to
  `_seeds.py` and `_recording.py`. No new module.
- **Existing behaviour:** `best_params_` can be another of several configs with exactly the same
  score, when trials ran at the same time.
- **Public API:** `challenger` on `HoldoutSearch` and `CVSearch`. `docs/api.md` describes it
  already, without `min_gain`, `gain` and `incumbent` in the result. The type of the result is
  not exported, like that of `check_steps`.
- **Memory:** the training data stays in memory for as long as the fitted search does.
- **Stored data:** new metrics and tags on the session's run. `trials.json` doesn't change.
- **Dependencies:** none.
