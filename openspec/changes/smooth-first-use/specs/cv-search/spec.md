# Spec Delta

## ADDED Requirements

### Requirement: Progress and best trial over folds
`CVSearch` SHALL take `verbose` and offer `best_index_`, both as for the holdout search.

#### Scenario: Fold scores of the best config
- **WHEN** a search with `cv=3` has finished, and one of its trials failed
- **THEN** `split0_test_score` to `split2_test_score` at `best_index_` have `best_score_` as their mean

#### Scenario: Quiet by default
- **WHEN** a search runs without `verbose`
- **THEN** Ray's progress of the trials is not printed
