# challenger Specification

## Purpose

Tells whether the best model of a search is any better than the one it would replace, by
scoring both on the same data that the search never saw.

## Requirements

### Requirement: Comparing with an incumbent
A fitted search, holdout or cross-validated, SHALL offer
`challenger(X_test, y_test, incumbent=None, min_gain=0.0)`. It SHALL score `best_estimator_`
and the incumbent on all rows of the test data, with the scorer of the search, and SHALL change
neither model, nor the test data, nor the results of the search. Without `scoring`, each model's
own `score` is used, so the gain only means something if both measure the same.

#### Scenario: Production model
- **WHEN** `incumbent` is a fitted model
- **THEN** it is scored as it is, and nothing is trained

#### Scenario: Another kind of model
- **WHEN** the search tuned a LightGBM model with `scoring="roc_auc"`, and `incumbent` is a fitted logistic regression
- **THEN** both are scored by ROC AUC

#### Scenario: Stage that edits its input
- **WHEN** a pipeline's stage changes its input in place
- **THEN** both models are scored on the original test rows, and the caller's `X_test` is unchanged

#### Scenario: No target
- **WHEN** a search was fitted without `y`, and `y_test` is None
- **THEN** both models are scored without a target

### Requirement: Result of a comparison
The result SHALL hold `estimator`, which is the search's `best_estimator_`, its `config` and
`score`, the `incumbent` model and `incumbent_score`, the `gain`, `is_better`, and
`parent_run_id`. The gain is the score less the incumbent's, so a positive one favours the new
model. `is_better` SHALL be true only if the gain is larger than `min_gain`. `parent_run_id` SHALL
name the session that the incumbent's config came from, and be None for a model passed as
`incumbent`.

#### Scenario: Better
- **WHEN** the new model scores 0.85 and the incumbent 0.80, with the default `min_gain`
- **THEN** the gain is 0.05, and `is_better` is true

#### Scenario: Gain within the margin
- **WHEN** the scorer is a negated error, the scores are -41.8 and -42.0, and `min_gain=0.5`
- **THEN** the gain is 0.2, and `is_better` is false

### Requirement: Incumbent from an earlier session
Without `incumbent`, the incumbent SHALL be the best completed config of the parent listed
first, trained again on all rows passed to `fit`, in the same way and with the same resources as
`best_estimator_`. If that parent has no completed trial, the next one with any SHALL be used.
It is the config that the parent's `best_params_` gave. For a parent that was interrupted before it
had one, it is the completed config with the highest score.

#### Scenario: Greedy search
- **WHEN** a greedy search has two parents, and `challenger` is called with test data only
- **THEN** the best config of the first parent is trained on all rows passed to `fit`, and `parent_run_id` names that parent

#### Scenario: Tied scores
- **WHEN** several trials of the parent had the same highest score, and ran at the same time
- **THEN** the incumbent's config is the parent's `best_params_`

#### Scenario: Interrupted parent
- **WHEN** the first parent was interrupted after some trials had completed
- **THEN** the incumbent's config is the best of those

#### Scenario: Whole number and fraction
- **WHEN** the parent's best config has `max_features=1`, which means one feature, and the space is now a range of fractions up to 1.0
- **THEN** the incumbent is trained with `1`, and is not taken for the same config as one with `1.0`

#### Scenario: Skipped by the search
- **WHEN** that config was pruned in this search, or lies outside its space
- **THEN** it is still the incumbent, with its own values

#### Scenario: Same config
- **WHEN** the search's best config sets the same values as the incumbent's
- **THEN** nothing is trained, `incumbent` is `best_estimator_`, the gain is 0, and `is_better` is false

#### Scenario: Parameters only one of them has
- **WHEN** a parameter was added to the space since that session, or is no longer searched
- **THEN** the incumbent gets the estimator's own value for the added one, and keeps its earlier value for the other

#### Scenario: Cross-validated search
- **WHEN** a cross-validated search is compared with its parent's config
- **THEN** the incumbent is trained with one plain `fit` on all rows

#### Scenario: Ray was shut down
- **WHEN** Ray has been shut down since a `fit` that used the default address
- **THEN** a local Ray is started again, as `fit` would

### Requirement: Configs that can't be restored
A tuple becomes a list in the trials file, and the keys of a dict become texts. Such a value
SHALL be taken from the current search space, or from the estimator, where one of them has it.
If neither does, the call SHALL raise an error that names the parameter and says to pass a model
as `incumbent`, rather than compare with another model. The same applies to a parameter that the
estimator doesn't accept, and to a parent that searched another type of model.

#### Scenario: Tuple in the space
- **WHEN** the incumbent's config has `hidden_layer_sizes=(100, 50)`, and the space still has that choice
- **THEN** the incumbent is trained with the tuple

#### Scenario: Tuple now set on the estimator
- **WHEN** `hidden_layer_sizes` is no longer searched, and the estimator has the value `(100, 50)`
- **THEN** the incumbent is trained with the tuple

#### Scenario: Tuple found nowhere
- **WHEN** neither the space nor the estimator has that value
- **THEN** an error names `hidden_layer_sizes`, and nothing is trained

#### Scenario: Another type of model
- **WHEN** the parent searched an XGBoost model, and the estimator is a LightGBM model, which accepts any parameter name
- **THEN** an error names both types, and nothing is trained

#### Scenario: Parameter the estimator doesn't list
- **WHEN** the parent searched LightGBM's `max_bin`, which `get_params` lists only once it is set
- **THEN** the incumbent is trained with its earlier value

### Requirement: Keeping the training data
A fitted search SHALL keep the data passed to `fit` for as long as it exists, without a copy of its own.
A pickle or clone of the search SHALL NOT contain it, apart from what `best_estimator_` itself
stores, as nearest neighbours do.

#### Scenario: Pickled search
- **WHEN** a search over a linear model, fitted on 100 MB of data, is pickled
- **THEN** the pickle doesn't contain that data, and the search itself still has it

#### Scenario: Restored search with a model
- **WHEN** a search is restored from a pickle, and `challenger` gets a fitted model as `incumbent`
- **THEN** the comparison works, and is recorded

#### Scenario: Restored search without a model
- **WHEN** a restored search is asked for a comparison that needs the incumbent trained, because its config is not the search's best one
- **THEN** an error says that the training data isn't stored with the search, and to pass a model as `incumbent`

### Requirement: Mistakes found before training
What can be checked without training SHALL raise an error before the incumbent is trained.

#### Scenario: Not fitted
- **WHEN** `challenger` is called before `fit`
- **THEN** sklearn's error for a model that isn't fitted is raised

#### Scenario: Fresh search
- **WHEN** a fresh search is asked for a comparison without `incumbent`
- **THEN** an error says that it has no parents, and to pass a model as `incumbent`

#### Scenario: Invalid margin
- **WHEN** `min_gain` is negative or not a finite number
- **THEN** an error names it and its value

#### Scenario: Test data that doesn't fit
- **WHEN** `X_test` and `y_test` differ in their number of rows, or `best_estimator_` can't be scored on them
- **THEN** the error is raised before any training

#### Scenario: Score that is not a number
- **WHEN** the scorer gives NaN for either model
- **THEN** an error says for which one, and nothing is recorded

#### Scenario: Session that no longer exists
- **WHEN** the search's MLflow run was deleted, or isn't on the server
- **THEN** an error names the run and the server, without credentials, before any training
