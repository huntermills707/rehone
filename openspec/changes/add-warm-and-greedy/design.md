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
| `client.search_runs` returns pages, and can filter on a tag's presence and the status. MLflow 3.9 accepts only ``tags.`rehone.session` LIKE '%'`` for the first | Use that form, and read all pages (D6) |
| A dict with integer keys has another JSON form after a round trip through a file: its keys sort differently | One function for comparing values (D2) |
| LightGBM's `max_bin` is not in `get_params()` until set. A plain `XGBClassifier()` leaves almost all parameters at `None` | Added parameters can lack a value (D2) |
| `MlflowClient` and the recording work without importing Ray | Read parents before Ray starts (D3) |
| With default pruning, 5 good configs in greedy left 1 or 2 completed trials | Pruning off by default there (D4) |
| `client.download_artifacts` shows a progress bar, and leaves a copy in `/tmp` unless given a folder | A temporary folder, and the variable for the bar set as `_recording._end` does for links |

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

Sort all completed trials by `(rank in their session, position of the parent)`. Go through
them in that order: fit each to the space (D2), skip it if it doesn't fit or equals one
already taken (without a warning), and stop at `n_seeds`. A rank is one more than the number of better trials,
so equal scores share one. The sort is stable, which settles what is left.

Choosing gives all warnings about configs: too few, not fitting, removed parameters (only for
configs that are used) and parents without completed trials. They are `UserWarning`s.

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
   If nothing is left, the config is not usable: otherwise, moving the model into a
   pipeline would turn every earlier config into the estimator's defaults.
2. Give added parameters the estimator's own value, from `get_params()`. One that isn't
   listed there counts as unusable, like `None` for a number.
3. Compare each value with its distribution. For categorical parameters, find the choice
   with the same JSON form and use the one from the space, which restores tuples and dict
   keys. For numbers, check the bounds and the step. A float range also takes integers, and
   turns them into floats; an integer range takes whole floats, and
   turns them into integers; a boolean is no number.

NumPy numbers become Python ones before any of this.

**The JSON form** goes through JSON and back, then sorts the keys:

```python
text = json.dumps(value, default=lambda v: v.item())     # NumPy numbers
json.dumps(json.loads(text, parse_float=number), sort_keys=True)
```

`number` turns a whole float into an integer, so `0.0` equals `0`, while `1`, `True` and
`"1"` stay apart. The round trip makes dict keys text before they are sorted. A value that
can't be written as JSON, such as a `StandardScaler()` on the estimator, equals nothing; the callback above raises
`AttributeError` for it, besides JSON's own `TypeError` and `ValueError`. The same function serves
choices, duplicates, the comparison in step 1 and recognising reused trials (D5).

If no config is usable, the error lists every parameter that stood in the way: for added
ones the estimator's value, and if no names match, the earlier and the current names.

The values used are those of the current space, so a config that passes can be given to
Optuna. Duplicates are found after this step, since two configs can become the same.

**Room for `param_defaults`.** Choosing configs takes the values for added parameters as a
plain dict, filled from `get_params()` by the caller. A later `param_defaults` would only
update that dict: declared values first, the estimator's own for the rest.

The template instead starts fresh when any parameter was removed or changed its kind, and
needs `param_defaults` and a `policy` for added ones. That throws away good configs for
small edits. It also lets greedy skip the check. Here greedy uses the same rule: less code,
and `trials.json` alone can't tell a tuple from a list.

Optuna's own `_contains` is private, so the number check is ours, ported from `space.py`.

### D3. When things are checked

`mode`, `parents` and `n_seeds` are checked with the other numbers. Then the MLflow server is
resolved and the parents are read, still before Ray starts, as the existing requirement
"Errors before the search starts" asks. `parents` is a list, tuple or array: its order matters, so sets are refused, and
`clone` can't copy a generator.

An error about a parent names the server, since the usual cause is the wrong one. Connection
and permission errors from MLflow are passed on. A parent's status isn't checked: what counts
is whether its file holds completed trials. The file is written when a session starts and
ends, so it is empty while one runs, and stays empty if its process was killed outright.

Greedy ignores `n_trials`. Refusing it would need a default of `None`, to tell "not set"
from "set to 30". `_check_numbers` still refuses an invalid one, as for every parameter. The
session records the number of trials that applied.

### D4. Running

`run_trials` gets the chosen configs and passes them to `OptunaSearch` as
`points_to_evaluate`. Greedy sets the number of trials to the number of configs, and leaves
pruning off unless asked. Nothing else differs between the modes. `fit` resolves
`enable_pruning=None` once, before the model is checked, and uses and records the result. Optuna counts reused trials towards `n_startup_trials`,
so a warm search is guided sooner. That suits its purpose: exploit what is known.

Reused configs use none of the sampler's random numbers, so a warm search with its parent's
`random_state` draws the parent's random configs again. Decided (user): that is what a seed
means, and it keeps replays exact. Making the seed from the parents as well was tried and
taken out. Whoever wants new configs uses `None` or another seed. Documented.

The template has its own sampler so that reused configs don't count. Left out.

### D5. Recording

Tags `rehone.mode` and `rehone.parents` (run IDs, separated by commas) on the session, and
`rehone.parent` on the child run of a reused trial. The trial is recognised by its config's
JSON form, and each reused config is matched once: the first trial with it that ends gets the
tag. Guided search may propose the same config again, often so in a small space, and might
even end first. The configs are identical, so it doesn't matter which of the two is tagged. `trials.json` doesn't change.

### D6. find_sessions

Uses the same rules as a search to find the experiment, except that it ignores the config's
`artifact_location`, as nothing is written. It must not create it, so the
lookup in `_locations.experiment` is split from the creation. MLflow itself may still set
up a local database, with its `Default` experiment. MLflow filters by tag and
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
- **An added parameter without a usable value on the estimator makes every earlier config
  unusable.** Common with XGBoost, where most are `None`, and with LightGBM's `max_depth=-1` or
  `reg_alpha=0.0` in a log range → The error names each with its value and says to set it. The
  docs say so too. If this turns out to be a nuisance, `param_defaults` is the way out.
- **Removing a parameter changes what an earlier config means**, unless the estimator has
  the old value → One warning names it if the value differs. The config is trained and scored
  again, so a config that no longer works loses to the others. Skipping such configs instead
  would throw away every earlier result whenever a parameter is fixed.
- **Pruning can stop the config that was best before, and thins out chains of sessions**, as
  only completed trials can be reused → Off by default for greedy. Documented for warm, and
  for greedy with `enable_pruning=True`.
- **Without pruning, a model detected through `partial_fit` trains with its own `fit`**, as in
  any search. In greedy, `SGDClassifier` can therefore train another number of passes than it
  did in its parent session → Document it; `enable_pruning=True` trains it as before.
- **Optuna can't tell `True` from `1` as choices of one parameter** → Nothing new: this
  already holds for fresh searches. The trial itself gets the right value.
- **Scores of a warm and a fresh session can't be compared** when the data differs →
  Documented already for splits; repeated for parents.
