# Spec Delta

## MODIFIED Requirements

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

## ADDED Requirements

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
