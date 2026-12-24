# run-locations Specification

## Purpose

Lets users choose where trials run and where sessions are stored, and makes sure
they can see those places, and any conflict, before a search starts.

## Requirements

### Requirement: Location configs
The system SHALL provide `MLflowConfig(tracking_uri, experiment_name,
artifact_location)` and `RayConfig(address, storage_path)`, both immutable, with every
field optional. A field that is set SHALL win over the environment. A field left out
SHALL use what MLflow or Ray would use by itself, including their environment
variables.

#### Scenario: No configs
- **WHEN** a search is fitted without either config and nothing is set in the environment
- **THEN** MLflow and Ray use their own local defaults

#### Scenario: Config and environment differ
- **WHEN** `MLFLOW_TRACKING_URI` is set and `MLflowConfig` gives another `tracking_uri`
- **THEN** the session is recorded at the config's address

#### Scenario: Experiment chosen in code
- **WHEN** the user called `mlflow.set_experiment("churn")` and gives no experiment in a config
- **THEN** the session is recorded in `churn`, even if `MLFLOW_EXPERIMENT_NAME` says otherwise

#### Scenario: Config names another server
- **WHEN** `MLflowConfig` gives a `tracking_uri` other than MLflow's current one
- **THEN** an experiment ID from the environment is ignored, because it belongs to the other server

#### Scenario: Only the environment
- **WHEN** `MLFLOW_TRACKING_URI` and `MLFLOW_EXPERIMENT_NAME` are set and no config is given
- **THEN** the session is recorded there

### Requirement: Showing the locations
Before the first trial, `fit` SHALL print the MLflow server, experiment, artifact
location, Ray address and storage path, and whether each came from a config, the
environment, an existing Ray connection or a default.

#### Scenario: Mixed sources
- **WHEN** the tracking address comes from a config and the rest are defaults
- **THEN** the printed lines say so for each of the five

### Requirement: Credentials stay hidden
rehone SHALL NOT print or record credentials inside an address, or write them to the
storage path. Errors raised by MLflow are passed on unchanged, and may show the address as
given. The documentation SHALL name MLflow's own ways to log in, which keep credentials
out of the address.

#### Scenario: Password in the address
- **WHEN** the tracking address is `http://user:secret@mlflow:5000`
- **THEN** neither `user` nor `secret` appears in the output, in MLflow or in any file under the Ray storage path

#### Scenario: MLflow's own login settings
- **WHEN** the login comes from `MLFLOW_TRACKING_USERNAME` and `MLFLOW_TRACKING_PASSWORD`, and the server can't be reached
- **THEN** the error does not show the password

### Requirement: Conflicts are errors
A location that contradicts what already exists SHALL raise an error naming both
values, before anything is recorded.

#### Scenario: Different artifact location
- **WHEN** the experiment exists with one artifact location and the config names another
- **THEN** an error names both, and no session is recorded

#### Scenario: Relative artifact location, used twice
- **WHEN** two searches use `artifact_location="artifacts"` from the same folder
- **THEN** the second is not a conflict

#### Scenario: Same address, used twice
- **WHEN** two searches in one process use `RayConfig(address="auto")`
- **THEN** the second uses the first one's connection, without an error

#### Scenario: "auto" after the user connected
- **WHEN** the process is already connected to Ray and `RayConfig` gives `address="auto"`
- **THEN** the search uses that connection, and shows it as an existing connection

#### Scenario: Already connected to another Ray cluster
- **WHEN** the process is connected to one Ray cluster and `RayConfig` names another
- **THEN** an error names both

#### Scenario: Already connected, no address given
- **WHEN** the process is connected to Ray and no address is given
- **THEN** the search uses that connection and leaves it open

#### Scenario: The user's code as a wheel
- **WHEN** the user connected with a Ray runtime environment that holds a wheel with their model class
- **THEN** the trials and the final fit can import it

### Requirement: No side effects on the caller's settings
A search SHALL NOT change MLflow's active tracking address, experiment or run in the
calling process, or how it reacts to Ctrl-C, and SHALL NOT load an env file.

#### Scenario: MLflow settings after a search
- **WHEN** a search with its own `MLflowConfig` has finished
- **THEN** `mlflow.get_tracking_uri()` returns what it did before

#### Scenario: Ctrl-C after a search
- **WHEN** a search has finished and the user presses Ctrl-C in their own later code
- **THEN** Python raises `KeyboardInterrupt`, as before the search

### Requirement: Running under uv
A search that starts Ray or connects to a cluster itself SHALL work in a script started
with `uv run --env-file`, without copying the project folder to the trials.

#### Scenario: Ignored env file
- **WHEN** `uv run --env-file prod.env python train.py` runs a search, and `prod.env` is in `.gitignore`, with a local Ray or with `RayConfig(address="auto")`
- **THEN** the trials run
