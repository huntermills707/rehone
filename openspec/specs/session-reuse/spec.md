# session-reuse Specification

## Purpose

Lets a search start from the best configs of earlier sessions, so that retraining on new
data takes less work than searching from nothing.

## Requirements

### Requirement: Modes
A search SHALL have a `mode`: `fresh` (the default) uses no earlier session, `warm` tries
earlier configs and then searches on, and `greedy` trains earlier configs only. Reused
configs SHALL be trained and scored on the current data like any other trial.

#### Scenario: Warm
- **WHEN** a search runs with `mode="warm"`, `n_seeds=5` and `n_trials=20`, and the parents have at least 5 usable configs
- **THEN** 20 trials run, 5 of them with earlier configs

#### Scenario: Greedy
- **WHEN** a search runs with `mode="greedy"` and `n_seeds=3`, and the parents have at least 3 usable configs
- **THEN** exactly 3 trials run, all with earlier configs, and the best completed one is refitted on all rows

#### Scenario: Number of trials in greedy
- **WHEN** `mode="greedy"`, `n_seeds=3` and `n_trials=20`
- **THEN** 3 trials run, without an error

### Requirement: Pruning by mode
In a search that can prune, unless the user sets it, pruning SHALL be on for `fresh` and `warm`, and off for `greedy`.
A value set by the user SHALL apply in every mode. With pruning on, reused configs SHALL be
pruned like any others. The session of a search that can prune SHALL record whether pruning was on.

#### Scenario: Greedy by default
- **WHEN** a greedy search reuses 5 configs, and `enable_pruning` is not set
- **THEN** every trial that doesn't fail completes, and its config can be reused by a later session

#### Scenario: Greedy with pruning
- **WHEN** a greedy search has `enable_pruning=True`
- **THEN** its trials can be pruned

#### Scenario: Warm by default
- **WHEN** a warm search doesn't set `enable_pruning`, and a reused config scores poorly at a pruning step
- **THEN** it is pruned like any other trial

#### Scenario: Cross-validated search
- **WHEN** a cross-validated search runs in any mode
- **THEN** no trial is pruned, and its session records nothing about pruning

### Requirement: Parents are explicit
`parents` SHALL hold the run IDs of earlier sessions on the MLflow server the search
records to. A search SHALL NOT use a session that isn't named there.

#### Scenario: Other sessions in the experiment
- **WHEN** the experiment holds three sessions and `parents` names one
- **THEN** every reused config comes from that one

#### Scenario: Parent that failed or was interrupted
- **WHEN** a parent session ended with an error or Ctrl-C after some trials had completed
- **THEN** its completed trials can be reused

#### Scenario: Parent without completed trials
- **WHEN** one of two parents holds no completed trials, for example because it is still running or its process was killed
- **THEN** the other one is used, and a warning names the empty one

### Requirement: Choosing configs from parents
Only completed trials SHALL be reused. They SHALL be ordered by their rank within their
own session, best first, whatever the size of that session. A rank is one more than the
number of better trials. Equal ranks SHALL follow the order of `parents`, then that of the
trials file. The same config SHALL be used once, at its best position. The first
`n_seeds` usable configs are taken.

#### Scenario: Small and large session
- **WHEN** `parents` names a session with 4 completed trials and one with 200, and `n_seeds=4`
- **THEN** the best two of each are reused

#### Scenario: More parents than seeds
- **WHEN** three parents are given and `n_seeds=2`
- **THEN** the best config of the first two parents listed is reused

#### Scenario: Different score levels
- **WHEN** every score of one parent is higher than every score of another
- **THEN** this does not change which configs are reused

#### Scenario: Equal scores
- **WHEN** a parent's scores are 0.9, 0.9 and 0.8
- **THEN** their ranks are 1, 1 and 3

#### Scenario: Pruned trial with the highest score
- **WHEN** a parent's pruned trial had the highest last score
- **THEN** it is not reused

#### Scenario: Same config in two parents
- **WHEN** two parents have the same best config
- **THEN** it is trained once, the next config takes the free place, and no warning is given

### Requirement: Fewer configs than asked for
If the parents hold fewer than `n_seeds` usable configs, the search SHALL use those there
are, and one warning SHALL give both numbers.

#### Scenario: Warm with too few
- **WHEN** `n_seeds=5` and `n_trials=20`, but the parents have 2 usable configs
- **THEN** 20 trials run, 2 of them with earlier configs, and a warning says 2 of 5

#### Scenario: Greedy with too few
- **WHEN** `n_seeds=5`, but the parents have 2 usable configs
- **THEN** 2 trials run, and a warning says 2 of 5

### Requirement: Fitting earlier configs to the current space
A reused config SHALL lie within the current search space. One with a value outside it
SHALL be skipped for the next best. One warning SHALL say how many did not fit before
`n_seeds` were found, and which parameters caused it. Equal numbers SHALL count as the same
value, however they are written.

#### Scenario: Narrower range
- **WHEN** an earlier config has `learning_rate=0.3` and the space now ends at 0.1
- **THEN** it is skipped, and the warning names `learning_rate`

#### Scenario: Tuples
- **WHEN** an earlier config held the choice `(100, 50)`, which the trials file stores as a list
- **THEN** the trial gets the tuple from the current space

#### Scenario: Dict choices
- **WHEN** an earlier config held the choice `{0: 1, 1: 5}`, whose keys the trials file stores as text
- **THEN** the trial gets the dict from the current space

#### Scenario: Whole numbers and floats
- **WHEN** a parameter had an integer range and now has a float range that covers the earlier value, or the other way round with a whole number
- **THEN** the config is reused

#### Scenario: Equal numbers
- **WHEN** an earlier config, or the estimator, has `0.0` and the choices are now `[0, 0.1, 1]`
- **THEN** the config is reused with 0

#### Scenario: Value off the grid
- **WHEN** an earlier value lies between the bounds of a distribution, but not on its step
- **THEN** the config is skipped

### Requirement: Parameters added or removed since
A searched parameter that an earlier config lacks SHALL take the estimator's own value,
which must lie within the space like any other. A config of which no earlier value is left
SHALL NOT be reused. A value for a parameter that is no longer
searched SHALL be left out, so that the estimator's own value applies. If that changes a
reused config, one warning SHALL name the parameters.

#### Scenario: Added parameter
- **WHEN** the space now also has `num_leaves` from 8 to 128, and the estimator has `num_leaves=31`
- **THEN** earlier configs are reused with `num_leaves=31`

#### Scenario: Added parameter without a usable value
- **WHEN** the space now also has `max_depth` from 2 to 20, and the estimator has `max_depth=None`
- **THEN** no earlier config is usable, and the error names `max_depth` and its value, and says to set it on the estimator

#### Scenario: Added parameter the estimator doesn't list
- **WHEN** the space now also has LightGBM's `max_bin`, which `get_params()` doesn't list until it is set
- **THEN** the same error says to set it

#### Scenario: Every name changed
- **WHEN** the parent searched `num_leaves`, and the model is now in a pipeline and the space has `model__num_leaves`
- **THEN** no earlier config is usable, and the error lists the earlier and the current names

#### Scenario: Removed parameter
- **WHEN** an earlier config has `subsample=0.7`, the space no longer has `subsample`, and the estimator has `subsample=1.0`
- **THEN** the config is reused with 1.0, and a warning names `subsample`

#### Scenario: Removed parameter, fixed at the earlier value
- **WHEN** an earlier config has `subsample=0.7`, the space no longer has `subsample`, and the estimator has `subsample=0.7`
- **THEN** the config is reused without a warning

#### Scenario: Removed parameter the model no longer has
- **WHEN** an earlier config has a parameter that the estimator doesn't have
- **THEN** the config is reused without it, and a warning names it

### Requirement: Different model
If a parent's model type differs from the current estimator's, the search SHALL go on, with
one warning that names both types.

#### Scenario: Another library
- **WHEN** the parent searched an `XGBClassifier` and the estimator is an `LGBMClassifier`
- **THEN** a warning names both

### Requirement: Mistakes with parents are errors
A mistake in `mode`, `parents` or `n_seeds` SHALL raise an error before any
trial runs and before a session is recorded.

#### Scenario: Unknown mode
- **WHEN** `mode="hot"`
- **THEN** an error lists the three modes

#### Scenario: No parents
- **WHEN** `mode` is `warm` or `greedy` and `parents` is empty
- **THEN** an error says that this mode needs parents

#### Scenario: Parents without a mode
- **WHEN** `parents` is given and `mode` is `fresh`
- **THEN** an error says that `fresh` uses no parents

#### Scenario: Not a list of run IDs
- **WHEN** `parents` is a string, or a set, which has no order
- **THEN** an error asks for a list

#### Scenario: More seeds than trials
- **WHEN** `mode="warm"` and `n_seeds` is larger than `n_trials`
- **THEN** an error names both numbers

#### Scenario: Not a session
- **WHEN** a parent doesn't exist, isn't a rehone session, has no trials file, or has one in an unknown format
- **THEN** an error names that parent and the MLflow server, without credentials

#### Scenario: Nothing to reuse
- **WHEN** no parent has a usable config
- **THEN** an error gives the reason, and no fresh search runs instead

### Requirement: Finding sessions
The system SHALL provide `find_sessions(mlflow_config=None, data_label=None, estimator=None)`. It SHALL
return the run IDs of the finished sessions in the experiment a search with that config
would record to, newest first. With `data_label`, only sessions with that label SHALL be
listed. It SHALL create no run, not create the experiment it looks for, and start no
Ray. MLflow itself may set up a new local store, with its `Default` experiment.

#### Scenario: By label
- **WHEN** the experiment holds sessions labelled `prod` and `sample`, and `data_label="prod"`
- **THEN** only the `prod` sessions are listed, the newest first

#### Scenario: Other runs
- **WHEN** the experiment also holds trials, failed sessions and runs from other tools
- **THEN** none of them are listed

#### Scenario: Nothing recorded yet
- **WHEN** the config names an experiment that doesn't exist
- **THEN** the list is empty, and the experiment still doesn't exist

#### Scenario: New local store
- **WHEN** no experiment is named, and the local store doesn't exist yet
- **THEN** the list is empty

#### Scenario: Another artifact location
- **WHEN** the config names an `artifact_location` that differs from the experiment's
- **THEN** the sessions are listed without an error, since nothing is written

#### Scenario: Many sessions
- **WHEN** there are more sessions than MLflow returns at once
- **THEN** all are listed

### Requirement: Parents of either class
Sessions of a holdout search and of a cross-validated search SHALL be usable as parents of
both, also together, without a warning about it. `find_sessions` SHALL list both.

#### Scenario: Thorough first, quick later
- **WHEN** a greedy holdout search names a cross-validated session as its parent
- **THEN** it trains the best configs of that session, by their mean score

#### Scenario: Both kinds together
- **WHEN** a cross-validated search names one parent of each class
- **THEN** the best config of the first one listed goes first, then the best of the other

### Requirement: Finding sessions of one model
`find_sessions` SHALL take `estimator`, last and by default None. With it, only sessions that searched the same type of
model SHALL be listed; for a pipeline, the same stages by name and type. Settings of the model SHALL NOT matter.

#### Scenario: By model
- **WHEN** the experiment holds sessions of a LightGBM model and of a random forest, and `estimator` is a LightGBM model with other settings
- **THEN** only the LightGBM sessions are listed, the newest first

#### Scenario: By pipeline
- **WHEN** `estimator` is a pipeline, and the experiment also holds sessions of its last stage alone
- **THEN** only sessions of a pipeline with the same stage names and types are listed

#### Scenario: By model and label
- **WHEN** both `estimator` and `data_label` are given
- **THEN** only sessions that match both are listed

#### Scenario: Not a model
- **WHEN** `estimator` is a class, such as `LGBMClassifier` without parentheses, or a text
- **THEN** an error says that a model is needed, instead of an empty list
