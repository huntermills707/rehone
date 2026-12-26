# Spec Delta

## MODIFIED Requirements

### Requirement: Best config
The best config SHALL be the one with the highest validation score among completed
trials, where completed means trained to full length. Among equal scores, it SHALL be that of
the trial that ended first. A pruned or failed trial SHALL never be the best, whatever it scored.

#### Scenario: Pruned trial with the highest score
- **WHEN** a trial that was pruned had scored higher than every completed trial
- **THEN** the best config comes from a completed trial

#### Scenario: Equal scores
- **WHEN** two trials that run at the same time complete with the same highest score
- **THEN** the best config is that of the one that ended first, also if the other started before it
