# Design

## Context

See proposal.md for the motivation and the specs for behaviour. Sessions already hold
`trials.json` (format 1) and the tags `rehone.session`, `rehone.data_label` and
`rehone.model_type`. The starting points in the template are `seeds.py` (228 lines) and
`space.py` (about 330).

Checked with a prototype on Ray, Optuna and a local MLflow store:

| Finding | Consequence |
|---|---|
| `OptunaSearch(points_to_evaluate=...)` runs given configs unchanged: floats, a stepped grid, tuples and types | No sampler of our own (D4) |
| With as many trials as given configs, exactly those run | Greedy needs no second path (D4) |
| With 4 trials at once, a random config can start before the given ones | Recognise reused trials by config, not by position (D5) |
| `client.search_runs` returns pages, and can filter on a tag's presence and the status | Read all pages (D6) |
| `client.download_artifacts` works without changing MLflow's settings, but shows a progress bar | Turn it off, if that needs no lasting change to the environment |

## Goals / Non-Goals

**Goals:**

- About 150 new lines, without comments, docstrings and blank lines (a guess). As before,
  a loose guide to keep us using what Optuna and MLflow offer.
- `CVSearch` can use the same function to choose configs.
- Weights for parents, and `param_defaults`, can each be added later in one place.

**Non-Goals:**

- Retraining earlier configs exactly as they were when the search space no longer allows
  them.

## Decisions

### D1. Order by rank within the session

Sort all completed trials by `(rank in their session, position of the parent)`, remove
duplicates, then take the first `n_seeds` that fit the space. Trials with equal scores
share a rank.

*Alternative:* the template's percentile, `(count - rank + 1) / count`. It depends on
session size: the second best of 4 gets 0.75, and falls behind the 50 best of 200. Pruning
makes that worse, as the count holds completed trials only: a second place out of 2
completed gets 0.5, although it beat most of 30 trials.

**Room for weights.** The order comes from one sort key. A weight per parent could later
divide the rank, with 1 as the default for each, which gives today's order. Until then,
the order of `parents` settles ties and leaving a parent out excludes it. No parameter is
reserved now.

### D2. One rule for the space, in both modes

For each earlier config, in order:

1. Leave out parameters that are no longer searched. Note those whose value differs from
   the estimator's, for the warning.
2. Give added parameters the estimator's own value, from `get_params()`.
3. Compare each value with its distribution. For categorical parameters, find the choice
   with the same JSON form and use the one from the space, which restores tuples and dict
   keys. For numbers, check the type, the bounds and the step.

The values used are those of the current space, so a config that passes can be given to
Optuna. Duplicates are removed after this step, since two configs can become the same.

**Room for `param_defaults`.** Choosing configs takes the values for added parameters as a
plain dict, filled from `get_params()` by the caller. A later `param_defaults` would only
update that dict: declared values first, the estimator's own for the rest.

The template instead starts fresh when any parameter was removed or changed its kind, and
needs `param_defaults` and a `policy` for added ones. That throws away good configs for
small edits. It also lets greedy skip the check. Here greedy uses the same rule: less code,
and `trials.json` alone can't tell a tuple from a list.

Optuna's own `_contains` is private, so the number check is ours, ported from `space.py`.

### D3. When things are checked

`mode`, `parents` and `n_seeds` are checked with the other numbers, before Ray
starts. Parents are read once the MLflow server is known, before the experiment is
created and the data is shared. So a wrong run ID costs a Ray start, but records nothing.

Greedy ignores `n_trials`. Refusing it would need a default of `None`, to tell "not set"
from "set to 30". The session records the number of trials that applied.

### D4. Running

`run_trials` gets the chosen configs and passes them to `OptunaSearch` as
`points_to_evaluate`. Greedy sets the number of trials to the number of configs; nothing
else differs between the modes. Optuna counts reused trials towards `n_startup_trials`,
so a warm search is guided sooner. That suits its purpose: exploit what is known.

The template has its own sampler so that reused configs don't count. Left out.

### D5. Recording

Tags `rehone.mode` and `rehone.parents` (run IDs, separated by commas) on the session, and
`rehone.parent` on the child run of a reused trial. The trial is recognised by its config's
JSON form. If guided search happens to propose a reused config again, that trial gets the
tag too, which is still true. `trials.json` doesn't change.

### D6. find_sessions

Uses the same rules as a search to find the experiment, but must not create it, so the
lookup in `_locations.experiment` is split from the creation. MLflow filters by tag and
status; the label is compared in Python, which avoids quoting it in a filter.

### D7. Layout

`src/rehone/_seeds.py` holds `find_sessions`, reading parents, and choosing configs. The
choosing is a plain function without MLflow or Ray, so most tests need neither. Like
`search.py`, the module imports MLflow only when used.

### Left out of the reference implementation

| Template | Why it is left out |
|---|---|
| `gamma` and session ages | Decided: no discount for now. Weights may come later |
| Percentiles | They depend on session size (D1) |
| `param_defaults`, `policy`, forced fresh start | The estimator's own values do the same job (D2) |
| Space fingerprint and comparison of distributions | Each config is checked by itself, so comparing whole spaces adds nothing |
| Sampler that counts proposals | Optuna's own count is good enough (D4) |
| Old formats | No old rehone sessions exist |
| Structured records of dropped configs | One warning says it |

## Risks / Trade-offs

- **The best of a poor, tiny session goes before the second best of a good one** →
  Decided. Parents are explicit, so such a session can be left out.
- **An added parameter whose value on the estimator is `None` makes every earlier config
  unusable**, such as `max_depth=None` → The error names the parameter and says to set it.
- **Removing a parameter changes what an earlier config means**, unless the estimator has
  the old value → One warning names it if the value differs. The config is trained and scored
  again, so a config that no longer works loses to the others. Skipping such configs instead
  would throw away every earlier result whenever a parameter is fixed.
- **Pruning can stop the config that was best before** → Turn pruning off to train every
  reused config to full length. Documented.
- **Scores of a warm and a fresh session can't be compared** when the data differs →
  Documented already for splits; repeated for parents.
