# Design

## Context

See `proposal.md` for why. `_trials.run_trials` builds Ray's `RunConfig` without `verbose`, so Ray uses level 1.
`_best` picks the best trial from the list that `cv_results_` is built from, in the same order. Every session has the tag
`rehone.model_type`, written by `_recording.model_type`, and `read_parents` compares it already.

## Goals / Non-Goals

**Goals:** small additions that use what Ray, sklearn and the recorded tags already offer.

**Non-Goals:** hiding every line. MLflow, Optuna and Ray each print a few when they start, and Ray a short summary.
Changing their loggers would be a side effect on the caller's settings.

## Decisions

### D1: `verbose` is Ray's own level

It is passed on as `RunConfig(verbose=int(...))`, and must be a `numbers.Integral` from 0 to 2, the levels Ray has. The
name is also sklearn's. `fit` checks it with the other numbers, before Ray starts. Ray itself fails on `1.0` and
`np.int64(1)`, and only once the session is recorded: hence the check of the type, and the `int`.

At 0, Ray still reports a trial that fails. In a notebook, or with
`RAY_AIR_NEW_OUTPUT=0`, it uses its older display, where 1 shows only a status table. The API page says so for
failed trials and notebooks.

- *A dict of arguments for `RunConfig`:* would open settings that rehone relies on, such as callbacks and storage.
- *A field of `RayConfig`:* that says where a search runs, and most users never make one.
- *One line per trial from rehone:* more code, and Ray has a display.

### D2: `verbose` isn't recorded

`_settings` leaves it out, like the locations. It has no effect on the result.

### D3: `best_index_` comes from the record that gave `best_params_`

The position of that same record in the list of trials, found by identity, not from the ranks: a failed trial's
rank is NaN, which `argmin` picks. `_best` keeps choosing the first of equal scores. It is a plain `int`.

### D4: `find_sessions` takes the estimator, not a name

The user has the estimator at hand, and it is what the search is given. It is compared through
`_recording.model_type`, so it can't differ from the tag. The new parameter comes last, so positional calls keep working.
A class or a text, anything without the `get_params` of an instance, is an error: it would match nothing.

- *A string:* the user would have to know the format of the tag.
- *Warning about other models, as today:* stays, for parents named by hand.

The type says nothing about the data: two LightGBM models for different targets still need a `data_label`. So do two
nets with different modules, as both are of skorch's class. The documentation says so.

### D5: What is only documented

- **`steps` holds decimals,** as unknown steps are NaN. sklearn and pandas do the same. A masked array would surprise more.
- **A default first search leaves little to reuse.** Pruning is what makes it fast.
- **`warm` with 10 trials or fewer** tries only random new configs. See "Out of scope" in the proposal.
- **A neural net's settings** are skorch's and torch's.

### D6: Left out of the reference implementation

Its own progress output and its summary tables. Ray's display is enough.

## Risks / Trade-offs

- [A long search looks as if it hangs] → The locations are printed first. The API page and the quick start say to set
  `verbose=1`, and that MLflow shows each trial as it ends.
- [Ray 2.55 treats the levels differently from the locked version] → CI's job `lowest` runs the same test of the output.
- [Tests that look for Ray's wording break with a new Ray] → They look for few, stable words, and compare level 0 with 1.
- [An error hidden by level 0] → rehone reports failed trials itself. A test covers it.
