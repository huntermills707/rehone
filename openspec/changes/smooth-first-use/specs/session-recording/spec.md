# Spec Delta

## ADDED Requirements

### Requirement: Settings that don't affect the result
The recorded settings SHALL NOT include `verbose`.

#### Scenario: Search with progress
- **WHEN** a search ran with `verbose=1`
- **THEN** its run has no parameter `verbose`
