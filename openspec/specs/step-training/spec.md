# step-training Specification

## Purpose

Trains any sklearn-style estimator to its full length, in steps where it can, so
that a caller can score a real fitted model partway through and decide whether
to go on. It also lets users check that their own adapter trains correctly.

## Requirements

### Requirement: Checkpoints are fitted estimators
At each checkpoint the system SHALL give the caller a real fitted estimator that
any sklearn scorer accepts, with the number of steps trained so far and whether
training is complete. A checkpoint's estimator is only guaranteed to stay
unchanged until the caller asks for the next one.

#### Scenario: Scoring partway through
- **WHEN** a 60-tree LightGBM or XGBoost classifier is trained with checkpoints 10 and 30
- **THEN** the caller receives estimators at 10, 30 and 60 steps
- **AND** each one works with the `accuracy`, `roc_auc_ovr` and `neg_log_loss` scorers
- **AND** only the one at 60 is marked complete

#### Scenario: Cloning a checkpoint
- **WHEN** a boosted model trained in several chunks to 60 trees is cloned and fitted again
- **THEN** the clone trains 60 trees, not the size of the last chunk

### Requirement: The caller controls checkpoints
The caller SHALL supply the checkpoints and SHALL be able to stop at any of them
without further training. Full length is always the last checkpoint. Checkpoints
at or beyond full length are ignored, and order and duplicates do not matter.

#### Scenario: Stopping early
- **WHEN** the caller stops after the checkpoint at 10 of 60 steps
- **THEN** no further training happens

#### Scenario: Checkpoints beyond full length
- **WHEN** a 100-tree model is trained with checkpoints 30, 100 and 200
- **THEN** the caller receives estimators at 30 and 100 steps only

#### Scenario: Invalid numbers
- **WHEN** `max_iter` or a checkpoint is less than 1
- **THEN** an error names the invalid value before any training

### Requirement: Full length
For a model trained through an adapter, full length SHALL be the smaller of the
model's own length and `max_iter`. Without a length of its own, it SHALL be
`max_iter`. A model trained to full length counts as fully trained.

#### Scenario: Model shorter than max_iter
- **WHEN** a 100-tree model is trained with `max_iter=300`
- **THEN** it trains 100 trees

#### Scenario: Model longer than max_iter
- **WHEN** a 500-tree model is trained with `max_iter=300`
- **THEN** it trains 300 trees, is marked complete, and reports 300 steps
- **AND** one warning says that `max_iter` shortened it

#### Scenario: XGBoost with its default length
- **WHEN** `XGBClassifier()`, whose `n_estimators` is `None`, is trained with `max_iter=300`
- **THEN** it trains 100 trees, as XGBoost itself would

#### Scenario: LightGBM length set through another name
- **WHEN** `LGBMClassifier(num_iterations=50)` is trained with `max_iter=300`
- **THEN** it trains 50 trees

#### Scenario: No length of its own
- **WHEN** a `partial_fit` model is trained in steps with `max_iter=20`
- **THEN** it trains 20 passes over the data

### Requirement: Pruning switch and model length
Turning pruning off SHALL NOT change the length of a model whose `fit` continues
from an earlier model: it trains to the same full length in one `fit`. A model
detected through `partial_fit` SHALL instead use its own `fit`, as configured,
when pruning is off.

#### Scenario: Boosted model with pruning off
- **WHEN** a 500-tree LightGBM or XGBoost model is trained with `max_iter=300` and pruning off
- **THEN** it trains 300 trees in a single `fit`, and the caller receives one estimator

#### Scenario: partial_fit model with pruning off
- **WHEN** an `SGDClassifier` is trained with pruning off
- **THEN** the result equals calling its own `fit`, and no warning is given

### Requirement: Choosing how to train
The system SHALL choose the first of these that applies: the adapter passed as
`steps`, epochs for a skorch net, `partial_fit`, a recognised `fit` argument for an earlier model, and
plain `fit`. skorch, LightGBM and XGBoost SHALL be recognised without importing them.

#### Scenario: Explicit adapter wins
- **WHEN** a model has `partial_fit` and the caller passes `steps`
- **THEN** the model is trained through the adapter passed

#### Scenario: Libraries not installed
- **WHEN** none of skorch, LightGBM and XGBoost is installed
- **THEN** the package imports, and trains sklearn models and models with an explicit adapter

#### Scenario: Another library with the same argument name
- **WHEN** a model's `fit` accepts `init_model` but the model is not LightGBM, as with CatBoost
- **THEN** it is not treated as LightGBM

#### Scenario: Model that passes several epochs per partial_fit call
- **WHEN** a model that is no skorch net has `partial_fit` and a `max_epochs` parameter, also one of a model inside it, as in `OneVsRestClassifier` or `MultiOutputRegressor` around a net
- **THEN** `partial_fit` is not used automatically, and the model gets a plain `fit`

#### Scenario: Classifier that partial_fit cannot handle
- **WHEN** a classifier with `partial_fit` has `class_weight="balanced"`, or `y` has several columns and the classifier is not an `MLPClassifier`
- **THEN** `partial_fit` is not used automatically, and the model gets a plain `fit`

### Requirement: Naming how a library continues
A user SHALL be able to support a library by naming two things: the parameter
for how many steps to train, and the `fit` argument that takes the earlier
model. For other cases, `steps` SHALL accept a user's own adapter object.

#### Scenario: Unknown library in one line
- **WHEN** a made-up library is trained with `steps=Resume(length="rounds", argument="previous")`
- **THEN** it trains in steps to full length, and matches one uninterrupted `fit`

#### Scenario: Length parameter left unset
- **WHEN** the length parameter is `None` and the user gave `default_length=100`
- **THEN** the model's own length is taken as 100
- **AND** without `default_length`, the model counts as having no length of its own

#### Scenario: User's own adapter object
- **WHEN** `steps` is an object that says how long a model is and how to train it from one step to another
- **THEN** the model trains in steps through that object

#### Scenario: Wrong name
- **WHEN** the named parameter or `fit` argument does not exist on the model
- **THEN** an error names what is missing before any training

### Requirement: Models that cannot train in steps
A model with no way to train in steps SHALL get one plain `fit`, exactly as
configured. `max_iter` does not apply to it. It SHALL be marked complete, with
its length reported as unknown. This is not an error.

#### Scenario: Random forest
- **WHEN** a 500-tree random forest is trained with `max_iter=300` and pruning on
- **THEN** it trains 500 trees in one `fit`, and the caller receives one estimator with an unknown length
- **AND** one warning says that pruning is disabled for it and that `max_iter` has no effect

#### Scenario: Boosting library in random forest mode
- **WHEN** the model is LightGBM with `boosting_type="rf"` or an XGBoost random forest
- **THEN** it is treated like any other random forest

#### Scenario: Pruning already off
- **WHEN** the same model is trained with pruning off
- **THEN** no warning is given

### Requirement: Early stopping configured on the model
When a model is trained through an adapter and has its own early stopping turned
on, the system SHALL raise an error before training. The error SHALL name the
parameter and say that pruning and `max_iter` control length. A model trained
with its own plain `fit` SHALL keep its early stopping.

#### Scenario: Early stopping on
- **WHEN** `XGBClassifier(early_stopping_rounds=5)`, `LGBMClassifier(early_stopping_round=5)` or `SGDClassifier(early_stopping=True)` is trained with pruning on
- **THEN** an error names that parameter, and nothing is trained

#### Scenario: Early stopping set but off
- **WHEN** the parameter is `None`, `False`, zero or negative
- **THEN** the model trains normally

#### Scenario: Early stopping with a plain fit
- **WHEN** `SGDClassifier(early_stopping=True)` is trained with pruning off
- **THEN** its own `fit` runs with early stopping, without an error

### Requirement: Chunks match uninterrupted training
For LightGBM and XGBoost without random sampling, training in chunks SHALL give
the same predictions as one `fit` of the same length. For any model with a fixed
seed, training again with the same data and checkpoints SHALL give the same
predictions.

#### Scenario: Unsampled boosting
- **WHEN** an unsampled LightGBM or XGBoost model is trained to 60 trees with checkpoints 10 and 30
- **THEN** its predictions match one `fit` of 60 trees

#### Scenario: Refit after a trial
- **WHEN** a LightGBM model with row and column sampling and a fixed seed is trained twice with the same checkpoints
- **THEN** both models give the same predictions

### Requirement: Warning about LightGBM's random draws
When a LightGBM model that draws at random is trained in more than one chunk,
the system SHALL warn once that the draws restart at each checkpoint, so the
result differs from uninterrupted training.

#### Scenario: Sampling in chunks
- **WHEN** a LightGBM model with row sampling, column sampling, extra trees, GOSS, DART or quantized gradients with random rounding is trained in three chunks
- **THEN** exactly one warning is given

#### Scenario: Nothing to warn about
- **WHEN** the model does not sample, sets `subsample` without `subsample_freq`, or trains in a single chunk
- **THEN** no such warning is given

### Requirement: partial_fit classifiers
A classifier trained through `partial_fit` SHALL be told every class label in
the training data on its first call. An `MLPClassifier` SHALL also train in steps on
several output columns.

#### Scenario: Multiclass with text labels
- **WHEN** an `SGDClassifier` is trained in steps on three text labels
- **THEN** every checkpoint can predict all three labels

#### Scenario: Several output columns
- **WHEN** an `MLPClassifier` is trained in steps on three columns of 0 and 1
- **THEN** every checkpoint predicts all columns, and sklearn's scorers accept it

### Requirement: Pipelines
In a pipeline, the stages before the last SHALL be fitted once per training run,
on the rows passed in, and only the last stage SHALL train in steps. Each
checkpoint SHALL be a fitted pipeline that accepts untransformed rows.

#### Scenario: Earlier stages fitted once
- **WHEN** a pipeline of a scaler and a LightGBM model is trained with three checkpoints
- **THEN** the scaler is fitted once, and each checkpoint predicts from raw rows

#### Scenario: Resampling stage
- **WHEN** an imbalanced-learn pipeline with a sampler, placed before or after a scaler, is trained in steps with an unsampled LightGBM model
- **THEN** the last stage trains on the resampled rows and labels, and predictions match the pipeline's own `fit`
- **AND** each checkpoint predicts one value per row passed in, without resampling

#### Scenario: Last stage cannot train in steps
- **WHEN** the last stage is a random forest
- **THEN** the pipeline gets one plain `fit` and the same warning as a random forest on its own

### Requirement: The caller's estimator is unchanged
Training SHALL NOT fit the estimator passed in, or change its parameters.

#### Scenario: Training twice
- **WHEN** the same estimator or pipeline object is trained twice
- **THEN** it is still unfitted with its original parameters, and the second run does not continue from the first

### Requirement: Public names
The package SHALL export `Resume`, `check_steps` and `StepTrainingWarning`, and
SHALL NOT export the training loop. Every warning this capability gives SHALL use
the `StepTrainingWarning` category.

#### Scenario: Importing
- **WHEN** a user imports the three names from `rehone`
- **THEN** all three are available, and `train_steps` is not

#### Scenario: Filtering warnings
- **WHEN** a user ignores `StepTrainingWarning` and trains a model that would warn
- **THEN** no warning from this capability is shown

### Requirement: Adapter check
The system SHALL provide a check that trains a model in chunks and in one go,
then reports whether the predictions agree and the largest difference. If the
caller says how to count a fitted model's steps, it SHALL also report whether
both counts equal the length asked for. A difference is reported, not raised.

#### Scenario: Correct adapter
- **WHEN** the check runs on an unsampled LightGBM model with a way to count its trees
- **THEN** `steps_match` and `predictions_match` are true, and `largest_gap` is close to zero

#### Scenario: Adapter that does not continue
- **WHEN** the check runs on an adapter that ignores the earlier model
- **THEN** `predictions_match` is false, and so is `steps_match` when a way to count is given

#### Scenario: No way to count steps
- **WHEN** the caller does not say how to count steps
- **THEN** `steps_match` is `None`, not true

#### Scenario: Model that cannot train in steps
- **WHEN** the check runs on a random forest
- **THEN** an error says there is no adapter to check
