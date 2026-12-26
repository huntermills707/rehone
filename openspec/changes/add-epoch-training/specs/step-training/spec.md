# Spec Delta

## MODIFIED Requirements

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
- **WHEN** a model that is no skorch net has `partial_fit` and a `max_epochs` parameter, also one of a model inside it, as in `MultiOutputClassifier` or `OneVsRestClassifier` around a net
- **THEN** `partial_fit` is not used automatically, and the model gets a plain `fit`

#### Scenario: Classifier that partial_fit cannot handle
- **WHEN** a classifier with `partial_fit` has `class_weight="balanced"`, also inside a `MultiOutputClassifier`, or `y` has several columns and the classifier is neither an `MLPClassifier` nor a `MultiOutputClassifier`
- **THEN** `partial_fit` is not used automatically, and the model gets a plain `fit`

### Requirement: Early stopping configured on the model
When a model is trained through an adapter and has its own early stopping turned
on, the system SHALL raise an error before training. The error SHALL name the
parameter and say that pruning and `max_iter` control length. A model trained
with its own plain `fit` SHALL keep its early stopping.

#### Scenario: Early stopping on
- **WHEN** `XGBClassifier(early_stopping_rounds=5)`, `LGBMClassifier(early_stopping_round=5)` or `SGDClassifier(early_stopping=True)`, also inside a `MultiOutputClassifier`, is trained with pruning on
- **THEN** an error names that parameter, and nothing is trained

#### Scenario: Early stopping set but off
- **WHEN** the parameter is `None`, `False`, zero or negative
- **THEN** the model trains normally

#### Scenario: Early stopping with a plain fit
- **WHEN** `SGDClassifier(early_stopping=True)` is trained with pruning off
- **THEN** its own `fit` runs with early stopping, without an error

### Requirement: partial_fit classifiers
A classifier trained through `partial_fit` SHALL be told every class label in
the training data on its first call. With several output columns, that SHALL work for
`MLPClassifier` and `MultiOutputClassifier`.

#### Scenario: Multiclass with text labels
- **WHEN** an `SGDClassifier` is trained in steps on three text labels
- **THEN** every checkpoint can predict all three labels

#### Scenario: Several output columns
- **WHEN** an `MLPClassifier` is trained in steps on three columns of 0 and 1, or a `MultiOutputClassifier` of an `SGDClassifier` on two columns of text labels
- **THEN** every checkpoint predicts all columns, and a poor trial can be pruned
