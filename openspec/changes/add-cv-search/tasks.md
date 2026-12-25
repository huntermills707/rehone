# Tasks

## 1. Shared base class

- [x] 1.1 Move what doesn't depend on how a config is scored from `HoldoutSearch` to a private `_Search` (D1), without changing behaviour. Verify that the whole suite passes with the tests unchanged, that warnings still point at the line that called `fit`, and that a seeded search with guided trials gives the same configs and scores as the commit before
- [x] 1.2 Replace the two row fields of `Task` by `splits` (D2). Verify that the whole suite passes, changing only the tests that build a `Task` themselves

## 2. Training on folds

- [ ] 2.1 Update `docs/api.md` first: the `CVSearch` signature, what `cv` takes, the error for `groups` with a whole number, the columns of `cv_results_`, parents of either class, that `max_iter` has no counterpart, that early stopping of LightGBM and XGBoost must be off, and that a model class should inherit from `BaseEstimator`. Keep the "not built yet" marks until 3.2. Verify that nothing there contradicts the specs
- [ ] 2.2 Add the folds (D3), with a function that needs no Ray. Verify with tests for each scenario under "Folds" and "Groups and kinds of input", for a multilabel target, boolean masks, the user's own class with `groups` of the wrong length, and one split. Kinds of input and the precomputed kernel are checked in 2.3
- [ ] 2.3 Train and score one config on the folds, and refit with a plain `fit` (D2). Verify with tests without Ray for each scenario under "Scoring a config": kinds of input and target, a precomputed kernel, a stage that edits its input with the caller's `X` unchanged, LightGBM and XGBoost with more than 1000 trees and with early stopping, also in a pipeline, a refitted model whose `fit` returns nothing, a fold that raises, and one whose score is not a number. Compare the fold scores with `cross_val_score`, or, for a sparse `y` and a scorer without `y`, which it refuses, with fitting and scoring each fold by hand

## 3. CVSearch

- [ ] 3.1 Add and export `CVSearch`, with its results (D4) and docstring. Verify with tests on Ray for the scenarios under "Searching with cross-validation", "Best config over folds" and "Results over folds", for failed folds, `clone`, `n_jobs`, a search without `y`, and that mistakes are found before Ray starts and before anything is recorded. Check its signature against `docs/api.md`, as for `HoldoutSearch`
- [ ] 3.2 Record the fold scores (D4). Verify with tests that read them back from MLflow for each scenario under "Fold scores" and "One run per session". Then remove the "not built yet" marks in `docs/api.md`, and add a short section to `README.md`. Cover rows sorted by time, model length compared with `HoldoutSearch`, slow models with many folds, and rows held back for a final check. Verify that the examples run as tests
- [ ] 3.3 Test the modes: warm and greedy with parents of the same class, of the other one in both directions, and of both together. Verify each scenario under "Parents of either class" and "Modes with cross-validation", with four trials at once

## 4. Integration

- [ ] 4.1 Add a cross-validated session to the remote retraining test, as a parent of a greedy holdout search, against the separate Ray cluster, MLflow server and S3-style store
- [ ] 4.2 Run the full suite on 3.11 and 3.14 with the `integrations` group and the S3 packages, and on 3.11 without them and with the lowest allowed versions. Verify that all pass
- [ ] 4.3 Count the new code without comments, docstrings and blank lines, apart from what moved, and report it against the guess of 100
- [ ] 4.4 Update `docs/openspec-brief.md` and `docs/design-notes.md`: change 3b built, and what a later change needs to know. Add pruning between folds and folds in parallel to `docs/backlog.md`. Verify that nothing left contradicts the specs
