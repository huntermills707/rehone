# neural-nets Specification

## Purpose

Lets both searches tune neural nets written for skorch, stops poor ones early, and finds
the mistakes that would otherwise only show after a long search.

## Requirements

### Requirement: Nets train epoch by epoch
`HoldoutSearch` SHALL recognise a skorch net without importing skorch, also as the last stage of a
pipeline, and train it in steps of one epoch. Its own length is `max_epochs`. An adapter passed as
`steps` still wins. A net whose class replaces skorch's way to fit SHALL be trained by its own `fit`.

#### Scenario: Poor net
- **WHEN** a search over nets of 30 epochs has pruning on and `grace_period=3`
- **THEN** some trials are pruned after 3, 9 or 27 epochs, and the completed ones trained 30

#### Scenario: Longer than max_iter
- **WHEN** a net of 50 epochs is searched with `max_iter=20`, with pruning on or off
- **THEN** its full length is 20 epochs, with the same warning as for other models
- **AND** a clone of `best_estimator_` has `max_epochs=20`

#### Scenario: Net with its own fit
- **WHEN** a subclass of a skorch net has a `fit` that prepares the data first
- **THEN** that `fit` runs, and a warning says that the net can't be pruned

#### Scenario: skorch not installed
- **WHEN** skorch isn't installed
- **THEN** the package imports, and searches over other models work

### Requirement: Same net as one fit
A net trained in chunks SHALL be the net that its own `fit` gives from the same random numbers, if
nothing else draws any in between, and if its `train_split` gives the same rows every time. That
includes what its callbacks do during and after training.

#### Scenario: Learning-rate schedule
- **WHEN** a net with a schedule that counts epochs, or one that waits for a plateau, is trained in three chunks
- **THEN** its predictions match one `fit`

#### Scenario: Callback that reads the net's length
- **WHEN** a callback lowers the learning rate towards the net's `max_epochs`, and the net is trained in three chunks to that length
- **THEN** its predictions match one `fit`

#### Scenario: Callback that restores the best epoch
- **WHEN** a net has a callback that loads the weights of its best epoch when training ends
- **THEN** the net at full length has them, as after one `fit`

### Requirement: Files a net writes
A net whose callbacks save files under relative paths SHALL neither read those of another trial or
search, nor change files in the folder that the search was started from.

#### Scenario: Checkpoints in the final fit
- **WHEN** a net with `Checkpoint(load_best=True)` is searched, and compared with `challenger`, from a folder with a `params.pt`
- **THEN** `params.pt` is unchanged, and the net has added no files to that folder

#### Scenario: Checkpoints in trials
- **WHEN** two trials of such a net run at once
- **THEN** each ends with the best weights of its own training

### Requirement: Early stopping of a net
Where rehone trains a net epoch by epoch, skorch's `EarlyStopping` among its callbacks SHALL be an
error before training, as for other models. `CVSearch`, which calls the net's own `fit`, SHALL keep it.

#### Scenario: Holdout search
- **WHEN** a net with `callbacks=[EarlyStopping()]`, or with that callback under a name of its own, is searched with `HoldoutSearch`
- **THEN** an error names `EarlyStopping`, before Ray starts

#### Scenario: Turned off
- **WHEN** the net has that callback as `("es", EarlyStopping())`, and `callbacks__es=None`
- **THEN** the net trains to its full length, without an error

#### Scenario: Another callback that stops the net
- **WHEN** some other callback ends the training of a net in a `HoldoutSearch`
- **THEN** that trial fails with an error saying that a callback stopped the net

#### Scenario: Cross-validated search
- **WHEN** a net with `callbacks=[EarlyStopping()]` is searched with `CVSearch`
- **THEN** every fold uses it, without an error

### Requirement: Rows a net holds back
If a net holds back part of its training rows for its own validation, as skorch does by default, both
searches SHALL train it as configured and warn once that `best_estimator_` won't train on all rows, and
that `train_split=None` changes that.

#### Scenario: Default net
- **WHEN** a net with skorch's default `train_split` is searched
- **THEN** one `StepTrainingWarning` names `train_split`

#### Scenario: Nothing held back
- **WHEN** `train_split` is None, or a split with validation data of the user's own
- **THEN** no such warning is given

### Requirement: Nets that can't be sent back
Trained nets come back from Ray's processes. For a net, also as the last stage of a pipeline, both
searches SHALL try that with one config of the space, unless `steps` is set,
and raise an error if the net can't be sent, before the first trial and before anything is created in
MLflow. It SHALL give the cause, and say that a net's classes must be in a file that can be imported.

#### Scenario: Module defined in the script
- **WHEN** the net's module class is defined in the script or notebook that calls `fit`
- **THEN** the error comes before any trial, and MLflow has neither a new run nor a new experiment

#### Scenario: Config that can't be built
- **WHEN** a net can't be built with the lowest values of the space, but can with others
- **THEN** the search runs, and only the trials with such a config fail

#### Scenario: Net that is already fitted
- **WHEN** the net passed to the search has been fitted before
- **THEN** the search works, or gives the same error, as for an unfitted one

#### Scenario: Module in a file
- **WHEN** the module class is imported from a file next to the script
- **THEN** the search works, and `best_estimator_` and the search can be pickled

#### Scenario: Versions that don't fit together
- **WHEN** the installed torch refuses to load what skorch has saved
- **THEN** the error comes before any trial, and names the parameter `torch_load_kwargs`

### Requirement: Comparing nets
`challenger` SHALL work for nets as for other models, and train the incumbent epoch by epoch like
`best_estimator_`.

#### Scenario: Net against its parent's config
- **WHEN** a greedy search over nets is compared with its first parent's best config
- **THEN** the incumbent has trained as many epochs as `best_estimator_`
