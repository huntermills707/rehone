# Spec Delta

## ADDED Requirements

### Requirement: Fold scores
A completed trial of a cross-validated search SHALL record its mean score as any other trial
records its score, the score of every fold in the order of the folds, and their standard
deviation. The session's settings SHALL hold `cv` as text.

#### Scenario: Five folds
- **WHEN** a trial with five folds completes
- **THEN** its run holds five fold scores, their mean and their standard deviation

#### Scenario: Trials file
- **WHEN** a cross-validated search has ended
- **THEN** its `trials.json` has the same format as that of a holdout search, with the mean as the score and the steps unknown

#### Scenario: Kind of session
- **WHEN** a cross-validated search has been fitted
- **THEN** its run is tagged as a session of `CVSearch`
