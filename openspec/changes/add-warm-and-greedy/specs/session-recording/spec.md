# Spec Delta

## ADDED Requirements

### Requirement: Origin of reused configs
A session SHALL record its mode and its parents. The child run of a trial with a reused
config SHALL name the parent it came from. If several parents had that config, it is the
one that gave it its position.

#### Scenario: Warm session
- **WHEN** a warm search with two parents has been fitted
- **THEN** its run holds the mode `warm` and both run IDs, and each reused trial's run names one of them

#### Scenario: New config
- **WHEN** a trial's config was drawn by the search
- **THEN** its run names no parent

#### Scenario: Chain of sessions
- **WHEN** a warm or greedy session is itself used as a parent
- **THEN** it works like any other session
