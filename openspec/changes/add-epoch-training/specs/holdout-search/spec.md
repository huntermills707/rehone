# Spec Delta

## MODIFIED Requirements

### Requirement: Errors before the search starts
Mistakes that can be found without training or Ray SHALL raise an error before Ray
starts and before anything is recorded.

#### Scenario: Unknown parameter name
- **WHEN** a name in the distributions is not a parameter of the estimator
- **THEN** an error names it

#### Scenario: Unknown parameter name of a net
- **WHEN** a name with `__` in the distributions, such as `modul__width`, is not a parameter of a skorch net, which only notices when it is built
- **THEN** every trial fails, and the error of the search names the parameter

#### Scenario: Early stopping on the model
- **WHEN** the estimator has its own early stopping on and would train in steps
- **THEN** the error from training in steps is raised once, not once per trial

#### Scenario: Invalid numbers
- **WHEN** `n_trials`, `max_concurrent_trials` or `grace_period` is below 1, or `reduction_factor` is not a whole number of at least 2
- **THEN** an error names the parameter and its value

#### Scenario: Choice that can't be stored
- **WHEN** a categorical choice can't be written as JSON, such as `StandardScaler()`
- **THEN** an error names the parameter and the choice

#### Scenario: Length only searched configs have
- **WHEN** the estimator has 2000 trees but the space only tries 100 to 500, with `max_iter=1000`
- **THEN** no warning says that `max_iter` shortens the model

### Requirement: Resources
Each trial SHALL reserve `resources_per_trial`, by default 1 CPU, and at most
`max_concurrent_trials` SHALL run at once. Where a model's `n_jobs` is unset, it
SHALL use the reserved CPUs. A value set by the user is kept. A model uses a reserved GPU only if the
user has set it up to, such as with `device="cuda"`.

#### Scenario: LightGBM without n_jobs
- **WHEN** trials reserve 2 CPUs and the LightGBM model has no `n_jobs`
- **THEN** each trial trains with 2 threads, not one per core of the machine
- **AND** `best_estimator_` has `n_jobs` unset again

#### Scenario: Less than one CPU
- **WHEN** `resources_per_trial` has no `cpu`, or a fraction of one
- **THEN** an unset `n_jobs` becomes 1

#### Scenario: Search from another thread
- **WHEN** Ray is already running and `fit` is called outside the main thread
- **THEN** the search works and returns its result

#### Scenario: Several searches in one process
- **WHEN** several searches run one after another
- **THEN** the data of a finished search no longer takes up Ray's memory

#### Scenario: Request no machine can meet
- **WHEN** a trial asks for more CPUs or GPUs than any machine in the cluster has
- **THEN** an error says so, instead of waiting forever

#### Scenario: One GPU per trial
- **WHEN** a model with `device="cuda"` is searched with `resources_per_trial={"gpu": 1}` on a machine with two GPUs, two trials at once
- **THEN** each trial trains on a GPU of its own, and so do the final fit and an incumbent that `challenger` trains

#### Scenario: Trials that share a GPU
- **WHEN** two trials at once reserve half a GPU each, on a machine with one
- **THEN** both train on it at the same time

#### Scenario: Caller without a GPU
- **WHEN** the trials ran on a GPU, and the process that called `fit` has none
- **THEN** `best_estimator_` predicts there
