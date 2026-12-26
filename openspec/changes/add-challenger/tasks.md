# Tasks

## 1. The incumbent

- [ ] 1.1 Update `docs/api.md` first: the signature with `min_gain`, the fields of the result, which earlier config is used and how it is trained, what a pickle leaves out, what is recorded, and the table on noise from the design. Say which session to list first, and let the example deploy `result.incumbent` if the new model is no better, and keep the run ID of the config in use for the next month. Keep the "not built yet" marks until 2.3. Verify that nothing there contradicts the specs
- [ ] 1.2 Find the best config of the first parent with a completed trial, and restore it for the current estimator (D2), without Ray or MLflow. Verify with tests for a recorded best config that is not the first of equal scores in `trials.json`, a missing and a cut-off `best_params`, a parent without completed trials, values outside the space, tuples and dicts in the space, on the estimator and in neither, a dict with keys above 9, `max_features=1` against `1.0`, added and removed parameters, LightGBM's `max_bin`, a name the estimator doesn't accept, a parent with another type of model, and whether two configs are the same, also when a tuple moved from the space to the estimator
- [ ] 1.3 Keep the task and that config on the fitted search, and leave the task out of a pickle (D1). Verify that a pickle of a search over a linear model doesn't grow with the data, that the search still has the data afterwards, that `clone` works, that a second `fit` replaces everything, that the data isn't copied, and that Ray's memory is still freed after a search

## 2. The comparison

- [ ] 2.1 Add `challenger` with a passed model, and its result (D3, D5). Verify with tests for every scenario under "Comparing with an incumbent" and "Result of a comparison", for an unfitted search and an invalid margin, and for sparse test data in COO format. Show with a counter that nothing is trained. Show in a new process that a restored search compares with a passed model without importing Ray
- [ ] 2.2 Train the incumbent from the first parent. Verify with tests on Ray for every scenario under "Incumbent from an earlier session", for `HoldoutSearch` with pruning on and off, and for `CVSearch`, and for one config that can't be restored. With `max_features=1` against `1.0`, show that a model is trained. Do the same for "Mistakes found before training", with a deleted run too and with configs that differ, and for a restored search without a model: a counter shows that nothing was trained. Compare the incumbent's predictions with those of a search whose best config it is
- [ ] 2.3 Record the comparison (D4). Verify with tests that read it back from MLflow for every scenario under "Latest comparison", and that a comparison that fails before it is recorded leaves the run as it was. Then remove the "not built yet" marks in `docs/api.md`, and add a short section to `README.md`. Verify that the examples run as tests

## 3. Integration

- [ ] 3.1 Add a comparison to the greedy search of the remote retraining test, against the separate Ray cluster, MLflow server and S3-style store. Make sure that the search's best config differs from its parent's, so that a model is trained, and verify that this happened on that cluster
- [ ] 3.2 Run the full suite on 3.11 and 3.14 with the `integrations` group and the S3 packages, and on 3.11 without them and with the lowest allowed versions. Verify that all pass
- [ ] 3.3 Count the new code without comments, docstrings and blank lines, and report it against the guess of 90
- [ ] 3.4 Update `docs/openspec-brief.md` and `docs/design-notes.md`: change 4 built, its open question settled, and what a later change needs to know. Verify that nothing left contradicts the specs
