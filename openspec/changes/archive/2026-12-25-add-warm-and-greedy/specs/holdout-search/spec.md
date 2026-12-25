# Spec Delta

## MODIFIED Requirements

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
