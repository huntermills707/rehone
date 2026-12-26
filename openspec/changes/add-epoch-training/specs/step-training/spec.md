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
- **WHEN** a model that is no skorch net has `partial_fit` and a `max_epochs` parameter, also one of a model inside it, as in `OneVsRestClassifier` or `MultiOutputRegressor` around a net
- **THEN** `partial_fit` is not used automatically, and the model gets a plain `fit`

#### Scenario: Classifier that partial_fit cannot handle
- **WHEN** a classifier with `partial_fit` has `class_weight="balanced"`, or `y` has several columns and the classifier is not an `MLPClassifier`
- **THEN** `partial_fit` is not used automatically, and the model gets a plain `fit`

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
