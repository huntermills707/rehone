# Spec Delta

## MODIFIED Requirements

### Requirement: Pruning by mode
In a search that can prune, unless the user sets it, pruning SHALL be on for `fresh` and `warm`, and off for `greedy`.
A value set by the user SHALL apply in every mode. With pruning on, reused configs SHALL be
pruned like any others. The session of a search that can prune SHALL record whether pruning was on.

#### Scenario: Greedy by default
- **WHEN** a greedy search reuses 5 configs, and `enable_pruning` is not set
- **THEN** every trial that doesn't fail completes, and its config can be reused by a later session

#### Scenario: Greedy with pruning
- **WHEN** a greedy search has `enable_pruning=True`
- **THEN** its trials can be pruned

#### Scenario: Warm by default
- **WHEN** a warm search doesn't set `enable_pruning`, and a reused config scores poorly at a pruning step
- **THEN** it is pruned like any other trial

#### Scenario: Cross-validated search
- **WHEN** a cross-validated search runs in any mode
- **THEN** no trial is pruned, and its session records nothing about pruning

## ADDED Requirements

### Requirement: Parents of either class
Sessions of a holdout search and of a cross-validated search SHALL be usable as parents of
both, also together, without a warning about it. `find_sessions` SHALL list both.

#### Scenario: Thorough first, quick later
- **WHEN** a greedy holdout search names a cross-validated session as its parent
- **THEN** it trains the best configs of that session, by their mean score

#### Scenario: Both kinds together
- **WHEN** a cross-validated search names one parent of each class
- **THEN** the best config of the first one listed goes first, then the best of the other
