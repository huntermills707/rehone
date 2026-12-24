# Tasks

## 1. Dependencies and locations

- [x] 1.1 Add `ray[tune]`, `optuna` and `mlflow` to the dependencies, with lower bounds that install on both 3.11 and 3.14. Verify that both resolve from wheels, the existing tests pass, and `import rehone` imports none of the three
- [x] 1.2 Add and export `MLflowConfig` and `RayConfig`, and resolve each location with its source, without credentials when shown (D8). Verify with tests for config, environment and default per field, and for an address with a password
- [x] 1.3 Find or create the experiment, and connect to Ray, with errors on conflicts. Verify with tests for each scenario under "Location configs" and "Conflicts are errors", including the same relative path and the same address used twice, and that MLflow's own settings are unchanged afterwards
- [x] 1.4 Make Ray work under `uv run` (D8). Verify with a small project in a temporary folder, started with `uv run --env-file` and an ignored env file, with a local Ray and with a separate Ray cluster on this machine

## 2. Trials

- [x] 2.1 Resolve `validation` and `groups` to one pair of index arrays (D1). Verify with tests for the default, rounding, each kind of input, an empty side, each scenario under "Bring your own splitter", and an unseeded random splitter giving all trials the same rows
- [x] 2.2 Add the trial: config, `n_jobs`, `train_steps`, scoring and reports, with warnings sent along (D2, D6, D9). Verify without Ray, by passing a fake report function: the steps scored, a random forest, a score that is not a number, nested `n_jobs`, and a user's own `n_jobs` kept
- [x] 2.3 Add the Ray and Optuna run with the callback that collects outcomes (D2, D3, D4). Verify with tests on a made-up model whose scores are known: which trials are pruned, a trial stopped on its last report counts as completed, a failed trial, pruning off, `grace_period` above `max_iter`, that Ray's memory use does not grow over three searches, that a model gives the same score in a reused process as alone, that fewer trials than `n_startup_trials` work, that the same seed gives the same configs one trial at a time, and that a failed trial does not reach Optuna as a result

## 3. HoldoutSearch

- [x] 3.1 Add and export `HoldoutSearch` with its parameters, and the checks before Ray starts (D1). Verify with tests for each scenario under "Errors before the search starts" that Ray was not started, and for `get_params`, `set_params` and `clone`
- [x] 3.2 Add the refit as a Ray task and the results (D5). Verify with tests: rows and length of `best_estimator_`, `n_jobs` unset again, a pruned trial with the highest score is not the best, a stage that edits its input, the caller's estimator unchanged, `neg_log_loss`, less than one CPU, searches on a DataFrame, a sparse matrix and a list of texts, a search from another thread, `cv_results_` as a DataFrame, and a pipeline
- [x] 3.3 Add failed-trial handling, the once-per-search warnings and the resource check (D9). Verify with tests for one and all trials failing, both warning scenarios, and a request no machine can meet
- [x] 3.4 Document the parameters in the docstring. For `validation` and `groups`, summarise "Validation and groups" in `docs/api.md`. Also cover `max_iter` for `partial_fit` models, how few trials complete, and reproducibility. In `docs/api.md`, mark `mode`, `parents` and `n_seeds` as not built yet. Verify that the signature in `docs/api.md` matches the code

- [x] 3.5 Add a few lines to `README.md` on choosing validation rows: the default, that any sklearn splitter works, and a link to `docs/api.md`. Verify with tests that every row of the table and both splitter examples in `docs/api.md` run, and that each error they mention is raised

## 4. Recording

- [x] 4.1 Record the session's run, its child runs as trials end, and `trials.json` (D7). Verify with tests that read everything back through MLflow: outcomes, scores by step, value types, `data_label`, tuples, a random forest, a pipeline's type, that an MLflow write failing on a completed, a pruned and a failed trial makes `fit` raise that error, a failed trial's error text, no password under the storage path, and that child runs exist while later trials still run
- [x] 4.2 Mark sessions that fail or are interrupted. Verify with tests for all trials failing and for a real interrupt signal sent to a child process during the trials, during the final fit, and after `fit` has returned
- [x] 4.3 Print the locations before the first trial. Verify with a test on the output, including sources and a hidden password

## 5. Integration

- [x] 5.1 Run the "Simplest", "Imbalanced data in a pipeline" and "A library rehone doesn't know" examples from `docs/api.md` as tests, with small data. Verify that they pass for LightGBM and XGBoost
- [x] 5.2 Test against a separate Ray cluster and MLflow server on this machine, with an S3-style artifact store if one can run locally. Send a small wheel with a model class through `runtime_env`, as in `docs/api.md`. Verify that trials ran on that cluster, both they and the final fit could import the wheel, and `trials.json` is in the store; report plainly if S3 could not be tested
- [x] 5.3 Measure the overhead per trial against the prototype's 3.2 s for 12 trials. Verify that it is about one second per trial and slot, and report the number
- [x] 5.4 Run the full suite on 3.11 and 3.14 with the `integrations` group, and on 3.11 without it and with the lowest allowed versions, in separate environments. Verify that all three pass
- [x] 5.5 Count the new code without comments, docstrings and blank lines, and report it. If it is well past 550, stop and discuss
- [x] 5.6 Update `README.md`, `docs/openspec-brief.md` and `docs/design-notes.md` with the decisions in proposal.md. Verify that the change 2 open questions are gone and nothing left contradicts the specs
