# Tasks

## 1. Training a net in steps

- [x] 1.1 Update `docs/api.md` first: a section on neural nets with an example, `grace_period` for nets, seeding the net and a random `ValidSplit`, the module class in a file, `train_split`, `EarlyStopping` in either search, `Checkpoint` without an absolute `dirname` and with `load_best=True`, files under relative paths being deleted after trials and the final fit, nets with a `fit` of their own, torch 2.16, reserving a GPU, and parents with another module. Mark it as not built until 2.3. Keep `train_steps` internal there. Verify that nothing contradicts the specs
- [x] 1.2 Add the test group `nets` with skorch and a CPU build of torch below 2.16, and `tests/toy_nets.py`. Verify that `uv sync --group nets` installs both on 3.11 and 3.14, and that the default environment still has neither
- [x] 1.3 Add `Epochs` and its detection (D1). Verify with tests that three chunks match one `fit` for a plain net, step and plateau schedules, a callback that loads the best epoch, one that reads `max_epochs`, and a module that is already an instance; that the length follows `max_iter` with pruning on and off; that a clone trains as long; that a pipeline works; that `steps` wins; and that a model with `max_epochs` that is no net still gets a plain `fit`, also a net inside `OneVsRestClassifier` and `MultiOutputRegressor`, and a net with a `fit` of its own
- [x] 1.4 Refuse `EarlyStopping` and warn about `train_split` (D2). Verify with tests for the callback in a list, as a named pair and as a class, turned off by name, for a net without it, for another callback that stops the net, and for each kind of `train_split` in the specs
- [x] 1.5 Train `MLPClassifier` with several output columns in steps (D4). Verify with a test that scores checkpoints with `f1_macro`, and one that `MultiOutputClassifier` and `OneVsRestClassifier` keep their plain `fit`

## 2. Searching over nets

- [x] 2.1 Check that a net can be sent back, before the first trial, and run that check and the final fit in a temporary folder (D3). Verify in processes of their own: a module in the script gives the error, with no run and no experiment created, one in a file next to the script works, and an unpickling error in the calling process, made up in the test, names `torch_load_kwargs`. Verify that a search goes on if its lowest values can't be built, that a net fitted before works, and that `steps` skips the check. Show with a counter that other models don't get the extra task
- [x] 2.2 Verify with tests on Ray: pruned and completed epochs, a fresh, warm and greedy chain, `CVSearch` with and without `EarlyStopping`, one warning for `train_split` per search in both classes, `challenger` with an incumbent that is trained, both scenarios on files a net writes, and pickling the search and `best_estimator_` afterwards
- [x] 2.3 Remove the mark in `docs/api.md`, add nets to `README.md` and take skorch and `MLPClassifier` with several columns off its list of what isn't stopped early. Verify that the examples run as tests

## 3. GPUs

- [ ] 3.1 Add `tests/test_gpu.py` for every GPU scenario in the specs, with a net and with XGBoost, and the example with a GPU in `docs/api.md`. The tests' models note which GPU they trained on. Verify that all of it is skipped without a GPU
- [ ] 3.2 Run `tests/test_gpu.py` and the whole suite on the machine with two GPUs. Verify that all pass and that none of the GPU tests was skipped. Remove afterwards what the runs left there

## 4. Integration

- [ ] 4.1 Run the full suite on this computer: on 3.11 and 3.14 with the groups `integrations` and `nets` and the S3 packages, and on 3.11 without them and with the lowest allowed versions. Verify that all pass
- [ ] 4.2 Count the new code without comments, docstrings and blank lines, and report it against the guess of 70
- [ ] 4.3 Update `docs/openspec-brief.md`, `docs/design-notes.md` and `docs/backlog.md`: change 5 built, the two-machine test as an idea to consider before the first release, several output columns done for `MLPClassifier`, with why `MultiOutputClassifier` was left out, and what a later change needs to know, with how to run the GPU tests. Verify that nothing left contradicts the specs
