# Tasks

## 1. Package skeleton

- [x] 1.1 Add `pyproject.toml` (hatchling, MIT, Python >=3.11, `scikit-learn>=1.6`, `numpy`; pytest in the `dev` group, LightGBM, XGBoost and imbalanced-learn in a separate `integrations` group) and an empty `src/rehone` package. Verify that `uv build` succeeds and `import rehone` works from the built wheel on 3.11 and 3.14

## 2. Core training

- [x] 2.1 Add `Resume` with `length`, `argument` and `default_length`, restoring the total length after each chunk (D2, D4). Verify with a made-up library in `tests/`: chunks match one fit, a clone of the result has the full length, `None` uses `default_length`, and a wrong name raises before training
- [x] 2.2 Add the internal `train_steps` in `_steps.py` for explicit adapters: argument checks, full length, dropping checkpoints past it, lazy training, the `max_iter` warning and `StepTrainingWarning` (D1, D8). Verify with tests for each scenario under "The caller controls checkpoints" and "Full length" that needs no booster, and for a user's own adapter object
- [x] 2.3 Add the internal `partial_fit` adapter and the plain `fit` fallback, with detection for both, including the `max_epochs` exception (D3). Verify with tests for `SGDClassifier` with text labels, `SGDClassifier` with pruning off, a random forest with pruning on and off, and a stub with `max_epochs`
- [x] 2.4 Refuse early stopping by name (D6). Verify with tests for on, off (`None`, `False`, 0, negative) and plain `fit` cases
- [x] 2.5 Support pipelines (D7). Verify with tests that a counting transformer is fitted once and sees only the rows passed in, checkpoints predict from raw rows, a one-stage pipeline and a `passthrough` stage work, `memory=` is used, the caller's pipeline stays unfitted, and an imbalanced-learn pipeline matches its own `fit` with the sampler before and after a scaler
- [x] 2.6 Document `train_steps` in its docstring: what `max_iter` means, what the pruning switch does to `partial_fit` models, when to turn it off, and that a checkpoint must be scored before continuing. Verify that `rehone` exports `Resume` and `StepTrainingWarning` but not `train_steps`

## 3. LightGBM and XGBoost

- [ ] 3.1 Detect XGBoost, with a default length of 100 and random forests excluded. Verify with tests: three chunks match one fit, the default model trains 100 trees, 500 trees with `max_iter=300` trains 300 with pruning on and off, `early_stopping_rounds` is refused, and an `XGBRFClassifier` gets a plain `fit`
- [ ] 3.2 Add the LightGBM adapter in `_lightgbm.py` (D5). Verify with tests: three chunks match one fit, every length alias is honoured, both early-stopping aliases are refused, `rf` mode gets a plain `fit`, and a stub shaped like CatBoost is not detected
- [ ] 3.3 Add the LightGBM warning. Verify with tests that each random setting in the spec gives exactly one warning, that no sampling, `subsample` alone and a single chunk give none, and that a sampled, seeded model trained twice with the same checkpoints gives the same predictions
- [ ] 3.4 Test checkpoints of both libraries with the `accuracy`, `roc_auc_ovr` and `neg_log_loss` scorers, on their own and in a pipeline. Verify that these tests pass
- [ ] 3.5 Document the LightGBM difference and the `Resume` one-liner in the README, and list `check_steps` as the way to try it. Verify that the `Resume` example runs in a test

## 4. Adapter check

- [ ] 4.1 Add and export `check_steps` and its result (D9), with a docstring example and the signature in `docs/api.md`. Verify with tests for a correct adapter, one that ignores the earlier model, one without `count`, sampled LightGBM (reported, not raised), a regressor, and a random forest (error)

## 5. Integration

- [ ] 5.1 Run the full test suite on Python 3.11 and 3.14 with the `integrations` group, and on 3.11 without it and with the lowest allowed scikit-learn. Use a separate environment for each so they can run at the same time. Verify that all three pass, and that in the third none of those libraries can be imported
- [ ] 5.2 Count the lines of `_steps.py` and `_lightgbm.py` without comments, docstrings and blank lines, and report the number. If it is well past 200, stop and discuss before going on
- [ ] 5.3 Update `docs/openspec-brief.md` and `docs/design-notes.md` with the decisions in proposal.md: rule 2 narrowed for `partial_fit`, `max_iter` and plain `fit`, early stopping, and Python versions. Verify that the change 1 open questions are gone, that nothing left contradicts the spec, and that `docs/api.md` matches the signatures as built
