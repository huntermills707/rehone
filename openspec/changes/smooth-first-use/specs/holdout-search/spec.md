# Spec Delta

## ADDED Requirements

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
