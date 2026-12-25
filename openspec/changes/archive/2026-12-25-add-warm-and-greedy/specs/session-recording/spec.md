# Spec Delta

## ADDED Requirements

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
