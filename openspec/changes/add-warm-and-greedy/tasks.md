# Tasks

## 1. Choosing configs

- [x] 1.1 Update `docs/api.md` first: `n_seeds=5`, `enable_pruning=None` and what it means in each mode, that greedy overrides `n_trials`, how configs are ordered, that greedy trains at most `n_seeds`, what happens to added and removed parameters, and that an added one needs a usable value on the estimator, with XGBoost as the example. Keep the "not built yet" marks until 3.3. Verify that nothing there contradicts the specs
- [x] 1.2 Add fitting one earlier config to the current space (D2), with the values for added parameters passed in as a dict. Verify with tests without MLflow or Ray for each scenario under "Fitting earlier configs to the current space" and "Parameters added or removed since", and for integers, booleans, `None`, `0` against `0.0`, NumPy numbers in ranges, among choices and for removed parameters, a value that can't be written as JSON, dict choices with more than 10 integer keys and with mixed keys, a log range, values exactly on a bound, and plain LightGBM and XGBoost models with an added parameter
- [x] 1.3 Add ordering, removing duplicates and the cut (D1), with all warnings about configs and the error when nothing is usable. Verify with tests without MLflow or Ray for each scenario under "Choosing configs from parents" and "Fewer configs than asked for", and that each warning is given once

## 2. Reading sessions

- [ ] 2.1 Split finding the experiment from creating it (D6). Verify that the existing location tests pass unchanged
- [ ] 2.2 Add and export `find_sessions`. Verify with tests for each scenario under "Finding sessions", a label with a quote in it, a local store that doesn't exist yet, an experiment from the environment, a conflicting `artifact_location` being ignored, and that Ray is not imported
- [ ] 2.3 Read parents: format checked, model type compared (D3). Verify with tests for a missing run, a run that is no session, a session without a trials file, an unknown format, a parent ended by Ctrl-C, one still running, and a different model type, that errors show the server without its password, and that no progress bar, file or changed setting is left behind

## 3. Modes

- [ ] 3.1 Add `mode`, `parents` and `n_seeds` to `HoldoutSearch`, `enable_pruning=None`, and their checks. Verify with tests for each scenario under "Mistakes with parents are errors", that Ray was not started and no session recorded, for `parents` as a NumPy array and as a set, and that `clone` works. Update `test_documented_signature`, which skips these parameters so far
- [ ] 3.2 Pass the configs to Optuna, and set the number of trials and the pruning for greedy (D4). Verify with tests on a made-up model: each scenario under "Modes", "Pruning by mode" and "Fewer configs than asked for", the warm scenario under "Choosing configs", tuples reaching the model, and that a fresh search with a seed tries the same configs as before
- [ ] 3.3 Record mode, parents, origins and the number of trials that applied (D5). Verify with tests that read them back from MLflow, with 4 trials at once, in a space so small that guided search repeats a reused config, and for a chain of fresh, warm and greedy sessions. Then remove the "not built yet" marks in `docs/api.md`
- [ ] 3.4 Document the parameters in the docstring, and add a short "Retraining" section to `README.md`. Cover pruning in each mode, that only completed trials can be reused, and that `partial_fit` models may train another length in greedy. Verify that the "Next month: warm or greedy" example in `docs/api.md` and the one in the README run as tests

## 4. Integration

- [ ] 4.1 Run fresh, then warm, then greedy with LightGBM and with XGBoost on data that changes in between, against the separate Ray cluster, MLflow server and S3-style store of the existing remote test. Verify that parents are read from that store, before Ray starts
- [ ] 4.2 Run the full suite on 3.11 and 3.14 with the `integrations` group, and on 3.11 without it and with the lowest allowed versions. Verify that all pass
- [ ] 4.3 Count the new code without comments, docstrings and blank lines, and report it against the guess of 150
- [ ] 4.4 Update `docs/openspec-brief.md` and `docs/design-notes.md`: change 3 built, pruning on by default except in greedy, its open questions gone, the top seed coming from the first parent listed rather than the most recent, weights for parents and `param_defaults` as later ideas in `docs/backlog.md`. Verify that nothing left contradicts the specs
