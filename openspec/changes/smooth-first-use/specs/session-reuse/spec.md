# Spec Delta

## MODIFIED Requirements

### Requirement: Finding sessions
The system SHALL provide `find_sessions(mlflow_config=None, data_label=None, estimator=None)`. It SHALL
return the run IDs of the finished sessions in the experiment a search with that config
would record to, newest first. With `data_label`, only sessions with that label SHALL be
listed. It SHALL create no run, not create the experiment it looks for, and start no
Ray. MLflow itself may set up a new local store, with its `Default` experiment.

#### Scenario: By label
- **WHEN** the experiment holds sessions labelled `prod` and `sample`, and `data_label="prod"`
- **THEN** only the `prod` sessions are listed, the newest first

#### Scenario: Other runs
- **WHEN** the experiment also holds trials, failed sessions and runs from other tools
- **THEN** none of them are listed

#### Scenario: Nothing recorded yet
- **WHEN** the config names an experiment that doesn't exist
- **THEN** the list is empty, and the experiment still doesn't exist

#### Scenario: New local store
- **WHEN** no experiment is named, and the local store doesn't exist yet
- **THEN** the list is empty

#### Scenario: Another artifact location
- **WHEN** the config names an `artifact_location` that differs from the experiment's
- **THEN** the sessions are listed without an error, since nothing is written

#### Scenario: Many sessions
- **WHEN** there are more sessions than MLflow returns at once
- **THEN** all are listed

## ADDED Requirements

### Requirement: Finding sessions of one model
`find_sessions` SHALL take `estimator`, last and by default None. With it, only sessions that searched the same type of
model SHALL be listed; for a pipeline, the same stages by name and type. Settings of the model SHALL NOT matter.

#### Scenario: By model
- **WHEN** the experiment holds sessions of a LightGBM model and of a random forest, and `estimator` is a LightGBM model with other settings
- **THEN** only the LightGBM sessions are listed, the newest first

#### Scenario: By pipeline
- **WHEN** `estimator` is a pipeline, and the experiment also holds sessions of its last stage alone
- **THEN** only sessions of a pipeline with the same stage names and types are listed

#### Scenario: By model and label
- **WHEN** both `estimator` and `data_label` are given
- **THEN** only sessions that match both are listed

#### Scenario: Not a model
- **WHEN** `estimator` is a class, such as `LGBMClassifier` without parentheses, or a text
- **THEN** an error says that a model is needed, instead of an empty list
