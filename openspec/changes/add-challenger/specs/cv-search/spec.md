# Spec Delta

## MODIFIED Requirements

### Requirement: Best config over folds
The best config SHALL be the one with the highest mean score, and among equal ones that of the
trial that ended first. The system SHALL then train it
once on all rows passed to `fit`, with a plain `fit` and the resources of a trial. The result
is `best_estimator_`.

#### Scenario: Rows used
- **WHEN** a search with `cv=5` has been fitted on 400 rows
- **THEN** `best_estimator_` was trained on all 400, and `best_score_` is the mean of the best trial's five scores
