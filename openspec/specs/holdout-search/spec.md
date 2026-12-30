# holdout-search Specification

## Purpose

Finds good hyperparameters for any sklearn-style estimator on one train/validation
split, stops poor trials early, and returns a model trained on all the data.

## Requirements

### Requirement: Searching with fit
The system SHALL provide a holdout search built from an estimator or pipeline and a
mapping of parameter names to Optuna distributions. `fit(X, y)` SHALL run `n_trials`
trials, each with its own config, and return the search. In greedy mode the number of
reused configs SHALL replace `n_trials`. The estimator passed in
SHALL stay unfitted and unchanged.

#### Scenario: Simplest search
- **WHEN** a user fits a search over two LightGBM parameters with only `n_trials` set
- **THEN** that many trials run, and `best_estimator_` predicts on new rows

#### Scenario: Pipeline
- **WHEN** the estimator is a pipeline and the distributions are named `model__num_leaves` and so on
- **THEN** each trial sets those parameters on the pipeline's stage

#### Scenario: Estimator unchanged
- **WHEN** a search has been fitted
- **THEN** the estimator passed in is unfitted, with its original parameters

### Requirement: Validation split
Every trial SHALL train on the same training rows and be scored on the same
validation rows, chosen by `validation`. A fraction SHALL take the last rows in the
order given, rounded up, without shuffling. The default is 0.2.

#### Scenario: Default split
- **WHEN** a search is fitted on 400 rows with the default `validation`
- **THEN** trials train on the first 320 rows and are scored on the last 80

#### Scenario: Not a usable fraction
- **WHEN** `validation` is a number that is not between 0 and 1
- **THEN** an error says so before any trial runs or anything is recorded

#### Scenario: Empty side
- **WHEN** any kind of `validation` leaves the training or the validation side without rows, such as a `PredefinedSplit` that marks every row as validation
- **THEN** an error names the empty side before any trial runs or anything is recorded

#### Scenario: Kinds of input
- **WHEN** `X` is an array, a DataFrame, a sparse matrix, or a list of texts for a pipeline with a vectorizer
- **THEN** the search works, and gives the model the same kind of input

### Requirement: Bring your own splitter
`validation` SHALL also accept any splitter that follows sklearn's splitter interface,
including the user's own class, and a list holding one pair of row index arrays. It
SHALL be used exactly as given, and SHALL give exactly one split. `fit` SHALL pass
`groups` to it.

#### Scenario: Random or stratified split
- **WHEN** `validation` is `ShuffleSplit(n_splits=1)` or `StratifiedShuffleSplit(n_splits=1)`
- **THEN** trials train and are scored on exactly the rows it chose, and all trials share them

#### Scenario: Split by date
- **WHEN** `validation` is a `PredefinedSplit` that marks the last month as validation
- **THEN** trials train on the other rows and are scored on the last month

#### Scenario: The user's own splitter
- **WHEN** `validation` is the user's own class with a `split` method, leaving a gap between training and validation rows
- **THEN** trials use exactly those rows, and the rows in the gap are not used by any trial

#### Scenario: Grouped rows
- **WHEN** `validation` is `GroupShuffleSplit(n_splits=1)` and `fit` gets `groups`
- **THEN** no group has rows on both sides

#### Scenario: Group splitter without groups
- **WHEN** `validation` is a group splitter and `fit` gets no `groups`
- **THEN** sklearn's error is raised before any trial runs or anything is recorded

#### Scenario: Groups of the wrong length
- **WHEN** `groups` does not have one label per row
- **THEN** an error says so before any trial runs or anything is recorded

#### Scenario: Index labels
- **WHEN** `X` is a DataFrame whose index doesn't start at 0, and `validation` is a pair of index arrays
- **THEN** the arrays are read as row positions

#### Scenario: Not exactly one split
- **WHEN** `validation` is a splitter with several splits, such as `KFold(5)` or `TimeSeriesSplit(5)`, or with none
- **THEN** an error says that a holdout search needs exactly one, before anything is recorded

#### Scenario: Groups with a fraction
- **WHEN** `fit` gets `groups` while `validation` is a fraction
- **THEN** an error says that a fraction ignores groups, and names a splitter that uses them

### Requirement: Choosing configs
Configs reused from earlier sessions SHALL be proposed first. Other configs SHALL be drawn at random from the distributions until `n_startup_trials`
trials, reused ones included, have ended without failing, and guided by earlier results after that. The
default is 10. Failed trials SHALL NOT guide the search. The same
`random_state` SHALL draw the same random configs in a fresh and a warm search.

#### Scenario: Fewer trials than the random start
- **WHEN** a search runs with `n_trials=5` and the default `n_startup_trials`
- **THEN** all five configs are random, and this is not an error

#### Scenario: Repeating a search
- **WHEN** the same search runs twice with the same integer `random_state`, one trial at a time, on a model with a fixed seed
- **THEN** both runs try the same configs and find the same best one

#### Scenario: Same seed as the parent
- **WHEN** a fresh search and a warm one that starts from it have the same `random_state` and a continuous space
- **THEN** the warm search's random configs are the first ones of the fresh search, and with another `random_state` they differ

#### Scenario: Warm start
- **WHEN** a warm search reuses 5 configs, with the default `n_startup_trials` and one trial at a time
- **THEN** the first 5 trials use them, the next 5 are random, and the rest are guided by all earlier ones

### Requirement: Pruning
With pruning on, a trial of a model that trains in steps SHALL be scored at the
pruning steps and at its full length, and stopped early if it scores poorly against
other trials at the same step. The pruning steps SHALL be `grace_period`, then each
`reduction_factor` times the one before, below the model's full length.

#### Scenario: Poor trial
- **WHEN** a trial scores among the worst at a pruning step
- **THEN** it trains no further and is recorded as pruned, with the steps it trained

#### Scenario: Number of scores
- **WHEN** a trial trains 300 steps with the default settings
- **THEN** it is scored at 10, 30, 90, 270 and 300 steps, and at no other

#### Scenario: Pruning off
- **WHEN** `enable_pruning=False`
- **THEN** every trial that doesn't fail completes, and is scored once

#### Scenario: Model that cannot train in steps
- **WHEN** the estimator is a random forest and pruning is on
- **THEN** every trial gets one plain `fit` and completes

#### Scenario: Grace period longer than max_iter
- **WHEN** `grace_period` is larger than `max_iter`
- **THEN** no trial is pruned, and the search still works

### Requirement: Best config
The best config SHALL be the one with the highest validation score among completed
trials, where completed means trained to full length. A pruned or failed trial SHALL
never be the best, whatever it scored.

#### Scenario: Pruned trial with the highest score
- **WHEN** a trial that was pruned had scored higher than every completed trial
- **THEN** the best config comes from a completed trial

### Requirement: Best estimator
After the trials, the system SHALL train the best config once more on all rows
passed to `fit`, to the same full length, at the same pruning steps and with the
same resources as a trial. The result is `best_estimator_`.

#### Scenario: Rows used
- **WHEN** a search has been fitted on 400 rows
- **THEN** `best_estimator_` was trained on all 400, and `best_score_` is the best trial's score on the 80 validation rows

#### Scenario: Length
- **WHEN** the best trial trained 300 steps
- **THEN** `best_estimator_` has 300 steps

#### Scenario: Pipeline stage that edits its input
- **WHEN** a stage changes an array, DataFrame, sparse matrix or list in place, also the rows of a list or of an array of objects
- **THEN** every checkpoint is scored on the original validation rows, the final fit gets the original rows, and the caller's `X` is unchanged

### Requirement: Scoring
`scoring` SHALL accept any sklearn scorer or scorer name. `None` SHALL use the
estimator's own `score`. Higher is better.

#### Scenario: Scorer that needs probabilities
- **WHEN** `scoring="neg_log_loss"` with a classifier that has `predict_proba`
- **THEN** every score, at pruning steps and at full length, uses it

### Requirement: Failed trials
A trial that raises, or whose score is not a number, SHALL be recorded as failed, and
the search SHALL go on. One warning SHALL give the number of failed trials and the
first error. If no trial completes, `fit` SHALL raise an error.

#### Scenario: One trial fails
- **WHEN** one of ten trials raises
- **THEN** the other nine finish, and the search returns the best of the completed ones with one warning

#### Scenario: Every trial fails
- **WHEN** every trial raises
- **THEN** `fit` raises an error that includes the first trial's error

### Requirement: Errors before the search starts
Mistakes that can be found without training or Ray SHALL raise an error before Ray
starts and before anything is recorded.

#### Scenario: Unknown parameter name
- **WHEN** a name in the distributions is not a parameter of the estimator
- **THEN** an error names it

#### Scenario: Unknown parameter name of a net
- **WHEN** a name with `__` in the distributions, such as `modul__width`, is not a parameter of a skorch net, which only notices when it is built
- **THEN** every trial fails, and the error of the search names the parameter

#### Scenario: Early stopping on the model
- **WHEN** the estimator has its own early stopping on and would train in steps
- **THEN** the error from training in steps is raised once, not once per trial

#### Scenario: Invalid numbers
- **WHEN** `n_trials`, `max_concurrent_trials` or `grace_period` is below 1, or `reduction_factor` is not a whole number of at least 2
- **THEN** an error names the parameter and its value

#### Scenario: Choice that can't be stored
- **WHEN** a categorical choice can't be written as JSON, such as `StandardScaler()`
- **THEN** an error names the parameter and the choice

#### Scenario: Length only searched configs have
- **WHEN** the estimator has 2000 trees but the space only tries 100 to 500, with `max_iter=1000`
- **THEN** no warning says that `max_iter` shortens the model

### Requirement: Step-training warnings once per search
A warning about training in steps SHALL reach the user once per search, however many
trials give it, in the process that called `fit`.

#### Scenario: Every trial would warn
- **WHEN** a search over a random forest runs 20 trials with pruning on
- **THEN** the user sees one `StepTrainingWarning` that pruning is disabled

#### Scenario: Only searched configs would warn
- **WHEN** the estimator itself gives no warning, but some searched configs train longer than `max_iter`
- **THEN** the user sees one `StepTrainingWarning` about it

### Requirement: Results
A fitted search SHALL offer `best_params_`, `best_score_`, `best_estimator_`,
`cv_results_` and `run_id_`. `cv_results_` SHALL hold one entry per trial with
sklearn's `params`, `mean_test_score` and `rank_test_score`, plus the outcome, the
steps trained and the last score. Scores and ranks SHALL cover completed trials only.

#### Scenario: Results as a table
- **WHEN** `cv_results_` is turned into a pandas DataFrame
- **THEN** it has one row per trial, and rank 1 has `best_params_` and `best_score_`

#### Scenario: Pruned trial in the results
- **WHEN** a trial was pruned at step 30
- **THEN** its `mean_test_score` is not a number, its outcome is `pruned`, its steps are 30, and its last score is the one at step 30

### Requirement: Resources
Each trial SHALL reserve `resources_per_trial`, by default 1 CPU, and at most
`max_concurrent_trials` SHALL run at once. Where a model's `n_jobs` is unset, it
SHALL use the reserved CPUs. A value set by the user is kept. A model uses a reserved GPU only if the
user has set it up to, such as with `device="cuda"`.

#### Scenario: LightGBM without n_jobs
- **WHEN** trials reserve 2 CPUs and the LightGBM model has no `n_jobs`
- **THEN** each trial trains with 2 threads, not one per core of the machine
- **AND** `best_estimator_` has `n_jobs` unset again

#### Scenario: Less than one CPU
- **WHEN** `resources_per_trial` has no `cpu`, or a fraction of one
- **THEN** an unset `n_jobs` becomes 1

#### Scenario: Search from another thread
- **WHEN** Ray is already running and `fit` is called outside the main thread
- **THEN** the search works and returns its result

#### Scenario: Several searches in one process
- **WHEN** several searches run one after another
- **THEN** the data of a finished search no longer takes up Ray's memory

#### Scenario: Request no machine can meet
- **WHEN** a trial asks for more CPUs or GPUs than any machine in the cluster has
- **THEN** an error says so, instead of waiting forever

#### Scenario: One GPU per trial
- **WHEN** a model with `device="cuda"` is searched with `resources_per_trial={"gpu": 1}` on a machine with two GPUs, two trials at once
- **THEN** each trial trains on a GPU of its own, and so do the final fit and an incumbent that `challenger` trains

#### Scenario: Trials that share a GPU
- **WHEN** two trials at once reserve half a GPU each, on a machine with one
- **THEN** both train on it at the same time

#### Scenario: Caller without a GPU
- **WHEN** the trials ran on a GPU, and the process that called `fit` has none
- **THEN** `best_estimator_` predicts there

### Requirement: sklearn parameters
The search SHALL support `get_params`, `set_params` and `clone`. Parameters SHALL be
checked by `fit`, not by the constructor. It SHALL NOT offer `predict`.

#### Scenario: Cloning a search
- **WHEN** a fitted search is cloned
- **THEN** the clone has the same parameters and no results

### Requirement: Progress output
The search SHALL take `verbose`, by default 0. With 0, Ray's progress of the trials SHALL NOT be printed. 1 SHALL print
it, and 2 SHALL print more. The locations, warnings and errors SHALL be shown at every level.

#### Scenario: Quiet by default
- **WHEN** a search in which no trial fails runs without `verbose`
- **THEN** the locations are printed, and no status table or message for a single trial

#### Scenario: Progress on request
- **WHEN** a script on a local Ray runs a search with `verbose=1`
- **THEN** Ray prints when each trial starts and completes

#### Scenario: Failed trial in a quiet search
- **WHEN** one trial fails with `verbose=0`
- **THEN** the warning still gives the number of failed trials and the first error

#### Scenario: Unknown level
- **WHEN** `verbose` is not one of the whole numbers 0, 1 and 2, such as 3 or 1.0
- **THEN** an error names the parameter and its value, before Ray starts and before anything is recorded

### Requirement: Position of the best trial
A fitted search SHALL offer `best_index_`, a whole number: the position in `cv_results_` of the trial that gave
`best_params_` and `best_score_`. Of several with the best score, it SHALL be the first.

#### Scenario: Looking up the best trial
- **WHEN** a search has finished
- **THEN** `params` and `mean_test_score` at `best_index_` are `best_params_` and `best_score_`

#### Scenario: Failed and pruned trials
- **WHEN** the first trial failed and another was pruned
- **THEN** `best_index_` is the position of the best completed trial, counting all trials
