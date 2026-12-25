# Spec Delta

## Purpose

Finds good hyperparameters by cross-validation, for data too small to trust the score of a
single validation split.

## ADDED Requirements

### Requirement: Searching with cross-validation
The system SHALL provide a cross-validated search with the interface of the holdout search,
except that `cv` replaces `validation`, and that it has no `max_iter`, `enable_pruning`,
`steps`, `grace_period` or `reduction_factor`. These requirements of `holdout-search` SHALL
apply to it unchanged: Choosing configs, Scoring, Failed trials, Resources and sklearn
parameters. So SHALL Searching with fit, and Errors before the search starts, except for
what concerns the parameters it doesn't have.

#### Scenario: Simplest search
- **WHEN** a user fits a search over one random forest parameter with only `n_trials` set
- **THEN** that many trials run, and `best_estimator_` predicts on new rows

#### Scenario: Pipeline
- **WHEN** the estimator is a pipeline with a scaler
- **THEN** the scaler is fitted again in every fold, on that fold's training rows only

#### Scenario: Unknown parameter name
- **WHEN** a name in the distributions is not a parameter of the estimator
- **THEN** an error names it, before Ray starts and before anything is recorded

#### Scenario: Holdout search
- **WHEN** a holdout search runs with the same settings and seed as before this change
- **THEN** it tries the same configs and gives the same results

### Requirement: Folds
`cv` SHALL accept what sklearn's `cv` does: a whole number, a splitter, including the user's
own class, or a list of pairs of row index arrays. The default is 5. A whole number SHALL
mean stratified folds for a classifier with binary or multiclass labels and plain ones
otherwise, without shuffling. The folds SHALL be made once per search, so that every trial
uses the same ones. `fit` SHALL pass `groups` to a splitter.

#### Scenario: Classifier
- **WHEN** a classifier is searched with the default `cv`
- **THEN** its folds are those of `StratifiedKFold(5)`

#### Scenario: Regressor
- **WHEN** a regressor is searched with `cv=3`
- **THEN** its folds are those of `KFold(3)`

#### Scenario: Unseeded splitter
- **WHEN** `cv` is `ShuffleSplit(n_splits=4)` without a `random_state`
- **THEN** all trials of the search use the same four splits

#### Scenario: Grouped rows
- **WHEN** `cv` is `GroupKFold(5)` and `fit` gets `groups`
- **THEN** no group has rows on both sides of any fold

#### Scenario: Rows sorted by time
- **WHEN** `cv` is `TimeSeriesSplit(5)`
- **THEN** every fold trains only on rows before those it is scored on

#### Scenario: Groups with a whole number
- **WHEN** `fit` gets `groups` while `cv` is a whole number
- **THEN** an error says that it ignores groups, and names a splitter that uses them

#### Scenario: Not usable
- **WHEN** `cv` is 1, gives no split, or gives one with an empty side
- **THEN** an error says so before Ray starts and before anything is recorded

### Requirement: Scoring a config
A trial SHALL train an unfitted copy of the model once per fold, with the model's own `fit`,
on that fold's training rows, and score it on the others. Its score SHALL be the plain mean of
the fold scores. Every trial that doesn't fail SHALL be completed. If a fold raises, or its
score is not a number, the trial SHALL fail.

#### Scenario: Same scores as sklearn
- **WHEN** a config of a seeded model has been tried
- **THEN** its fold scores equal those of sklearn's `cross_val_score` with the same folds and scorer

#### Scenario: Model that could train in steps
- **WHEN** the estimator is an `LGBMClassifier` with 2000 trees
- **THEN** every fold trains 2000 trees in one `fit`, and no `StepTrainingWarning` is given

#### Scenario: Model with early stopping of its own
- **WHEN** the estimator is an `SGDClassifier` with `early_stopping=True`
- **THEN** every fold uses it, without an error

#### Scenario: One fold fails
- **WHEN** a config raises an error in the third of five folds
- **THEN** the trial is recorded as failed with that error, its other folds don't count, and the search goes on

#### Scenario: Stage that edits its input
- **WHEN** a pipeline's stage changes `X` in place
- **THEN** every fold still gets the original rows

### Requirement: Best config over folds
The best config SHALL be the one with the highest mean score. The system SHALL then train it
once on all rows passed to `fit`, with a plain `fit` and the resources of a trial. The result
is `best_estimator_`.

#### Scenario: Rows used
- **WHEN** a search with `cv=5` has been fitted on 400 rows
- **THEN** `best_estimator_` was trained on all 400, and `best_score_` is the mean of the best trial's five scores

### Requirement: Results over folds
`cv_results_` SHALL hold one entry per trial with sklearn's `params`, `mean_test_score`,
`std_test_score`, `rank_test_score` and one `split<i>_test_score` per fold, plus the outcome.
A failed trial SHALL have none of the scores. `best_params_`, `best_score_`, `best_estimator_`
and `run_id_` SHALL be as for the holdout search.

#### Scenario: Results as a table
- **WHEN** `cv_results_` of a search with `cv=3` is turned into a pandas DataFrame
- **THEN** it has one row per trial, with `split0_test_score` to `split2_test_score`, their mean and their standard deviation as sklearn computes it

#### Scenario: Failed trial in the results
- **WHEN** a trial failed in its last fold
- **THEN** all its scores, and its rank, are not a number

### Requirement: Modes with cross-validation
`mode`, `parents` and `n_seeds` SHALL work as for the holdout search, as `session-reuse`
describes.

#### Scenario: Greedy
- **WHEN** a greedy search with `cv=5` reuses 3 configs
- **THEN** 3 trials run, each with 5 folds, and the best is refitted on all rows
