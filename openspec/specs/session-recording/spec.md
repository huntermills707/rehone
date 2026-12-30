# session-recording Specification

## Purpose

Records each search session in MLflow, so that people can compare trials and later
sessions can start from what this one learned.

## Requirements

### Requirement: One run per session
Each `fit` SHALL create one MLflow run for the session. It SHALL hold the search
settings, with `scoring`, the estimator, and `validation` or `cv`, whichever the search has, as text, the search space, the model's type,
the number of rows and, where it has them, columns, the best score and params, and
`data_label` if given. Its ID SHALL be the search's `run_id_`.

#### Scenario: Finding the session
- **WHEN** a search with `data_label="prod"` has been fitted
- **THEN** the run named by `run_id_` is finished, and is tagged as a rehone session with the label `prod`

#### Scenario: Pipeline's type
- **WHEN** the estimator is a pipeline
- **THEN** the model's type lists each stage's name and full class name

#### Scenario: Settings of a cross-validated search
- **WHEN** a cross-validated search with `cv=5` has been fitted
- **THEN** its run holds `cv` and none of the parameters that only the holdout search has

### Requirement: One child run per trial
Each trial SHALL be a child run holding its params, its outcome (completed, pruned or
failed), the steps trained, and its score at each step where it was scored. It SHALL be
recorded when the trial ends, not at the end of the search.

#### Scenario: Pruned trial
- **WHEN** a trial was pruned at step 30
- **THEN** its run has the outcome `pruned`, and scores at steps 10 and 30

#### Scenario: Model without steps
- **WHEN** a random forest trial completes
- **THEN** its one score is recorded at step 0, and the number of steps as unknown

#### Scenario: Failed trial
- **WHEN** a trial raised an error
- **THEN** its run has MLflow's failed status, and holds the error's text

#### Scenario: Search that dies halfway
- **WHEN** the process is killed after 8 of 20 trials have ended
- **THEN** those 8 are already in MLflow

### Requirement: Trials file
The session's run SHALL hold one `trials.json` with the search space and, for every
trial, its config as JSON values, outcome, steps and score. It SHALL be stored in the experiment's artifact location.

#### Scenario: Reading configs back
- **WHEN** a config held an integer, a float, a string and a boolean
- **THEN** reading `trials.json` gives the same values and types

#### Scenario: Tuples
- **WHEN** a categorical choice is a tuple, such as `hidden_layer_sizes=(100, 50)`
- **THEN** trials get the tuple, and `trials.json` holds it as a list, as JSON does

### Requirement: Sessions that don't finish
If `fit` raises after the session's run was created, the run SHALL be marked as failed
and the error raised to the caller. If the user interrupts the search, the run SHALL
be marked as killed, and `fit` SHALL raise instead of returning a result.

#### Scenario: No trial completes
- **WHEN** every trial fails
- **THEN** the session's run is marked as failed

#### Scenario: MLflow can't be written to
- **WHEN** writing a trial's run fails during the search, for a completed, pruned or failed trial
- **THEN** no new trials start, and `fit` raises that error, even if the server stays unreachable

#### Scenario: Interrupted
- **WHEN** the user presses Ctrl-C during the trials or during the final fit
- **THEN** the session's run is marked as killed, and `fit` raises `KeyboardInterrupt`

### Requirement: Origin of reused configs
A session SHALL record its mode, its parents and the number of trials that applied. For
each reused config, the first trial with it to end SHALL name the parent it came from. If several parents had that config, it is the
one that gave it its position.

#### Scenario: Warm session
- **WHEN** a warm search with two parents has been fitted
- **THEN** its run holds the mode `warm` and both run IDs, and for each reused config one trial's run names one of them

#### Scenario: New config
- **WHEN** a trial's config differs from every reused one
- **THEN** its run names no parent

#### Scenario: Reused config proposed again
- **WHEN** guided search proposes a config that was already reused
- **THEN** only one of the two runs names the parent

#### Scenario: Greedy session
- **WHEN** a greedy search with `n_trials=30` reused 3 configs
- **THEN** its run records 3 trials

#### Scenario: Chain of sessions
- **WHEN** a warm or greedy session is itself used as a parent
- **THEN** it works like any other session

### Requirement: Fold scores
A completed trial of a cross-validated search SHALL record its mean score as any other trial
records its score, the score of every fold in the order of the folds, and their standard
deviation.

#### Scenario: Five folds
- **WHEN** a trial with five folds completes
- **THEN** its run holds five fold scores, their mean and their standard deviation

#### Scenario: Trials file
- **WHEN** a cross-validated search has ended
- **THEN** its `trials.json` has the same format as that of a holdout search, with the mean as the score and the steps unknown

#### Scenario: Kind of session
- **WHEN** a cross-validated search has been fitted
- **THEN** its run is tagged as a session of `CVSearch`

### Requirement: Latest comparison
A comparison with an incumbent SHALL be recorded in the session's run: both scores, the gain,
`min_gain`, whether the new model was better, and what the incumbent was, either the parent it
came from or the type of the model passed in. A later comparison SHALL replace these values. The
session SHALL stay finished, and nothing SHALL be written to a model registry.

#### Scenario: Compared with a parent's config
- **WHEN** `challenger` has compared a search with the best config of its parent
- **THEN** the session's run holds both scores and the gain, and names that parent

#### Scenario: Compared with a model
- **WHEN** a fitted pipeline was passed as `incumbent`
- **THEN** the session's run holds its type, as it does for the search's own estimator

#### Scenario: Compared twice
- **WHEN** `challenger` is called again with other test data
- **THEN** the session's run shows the values of the second comparison only

### Requirement: Settings that don't affect the result
The recorded settings SHALL NOT include `verbose`.

#### Scenario: Search with progress
- **WHEN** a search ran with `verbose=1`
- **THEN** its run has no parameter `verbose`
