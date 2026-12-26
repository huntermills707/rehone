# Spec Delta

## ADDED Requirements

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

#### Scenario: Reused later
- **WHEN** a session with a recorded comparison is used as a parent
- **THEN** it works like any other session
