# Tasks

## 1. Choosing configs

- [ ] 1.1 Update `docs/api.md` first: `n_seeds=5`, that greedy overrides `n_trials`, how configs are ordered, that greedy trains at most `n_seeds`, and what happens to added and removed parameters. Keep the "not built yet" marks until 3.3. Verify that nothing there contradicts the specs
- [ ] 1.2 Add fitting one earlier config to the current space (D2), with the values for added parameters passed in as a dict. Verify with tests without MLflow or Ray for each scenario under "Fitting earlier configs to the current space" and "Parameters added or removed since", and for integers, booleans, `None`, a dict choice, a log range and values exactly on a bound
- [ ] 1.3 Add ordering, removing duplicates and the cut (D1), with the warnings and the error when nothing is usable. Verify with tests without MLflow or Ray for each scenario under "Choosing configs from parents", and for equal scores

## 2. Reading sessions

- [ ] 2.1 Split finding the experiment from creating it (D6). Verify that the existing location tests pass unchanged
- [ ] 2.2 Add and export `find_sessions`. Verify with tests for each scenario under "Finding sessions", a label with a quote in it, an experiment from the environment, and that Ray is not imported
- [ ] 2.3 Read parents: status ignored, format checked, model type compared (D3). Verify with tests for a missing run, a run that is no session, an unknown format, an interrupted parent, a parent without completed trials, and a different model type, and that MLflow's own settings are unchanged

## 3. Modes

- [ ] 3.1 Add `mode`, `parents` and `n_seeds` to `HoldoutSearch`, and their checks. Verify with tests for each scenario under "Mistakes with parents are errors", that Ray was not started for those that need no server, that no session is recorded for the others, and that `clone` works
- [ ] 3.2 Pass the configs to Optuna, set the number of trials for greedy, and warn when there are fewer configs than `n_seeds` (D4). Verify with tests on a made-up model: each scenario under "Modes" and "Fewer configs than asked for", the warm scenario under "Choosing configs", tuples reaching the model, and that a fresh search with a seed tries the same configs as before
- [ ] 3.3 Record mode, parents and origins (D5). Verify with tests that read them back from MLflow, with 4 trials at once, and for a chain of fresh, warm and greedy sessions. Then remove the "not built yet" marks in `docs/api.md`
- [ ] 3.4 Document the parameters in the docstring, and add a short "Retraining" section to `README.md`. Cover that pruning also applies to reused configs. Verify that the "Next month: warm or greedy" example in `docs/api.md` and the one in the README run as tests

## 4. Integration

- [ ] 4.1 Run fresh, then warm, then greedy with LightGBM and with XGBoost on data that changes in between, against the separate Ray cluster, MLflow server and S3-style store of the existing remote test. Verify that parents are read from that store
- [ ] 4.2 Run the full suite on 3.11 and 3.14 with the `integrations` group, and on 3.11 without it and with the lowest allowed versions. Verify that all pass
- [ ] 4.3 Count the new code without comments, docstrings and blank lines, and report it against the guess of 150
- [ ] 4.4 Update `docs/openspec-brief.md` and `docs/design-notes.md`: change 3 built, its open questions gone, weights for parents and `param_defaults` as later ideas in `docs/backlog.md`. Verify that nothing left contradicts the specs
