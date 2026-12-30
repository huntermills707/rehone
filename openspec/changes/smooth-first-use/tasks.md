# Tasks

Write the test first in groups 1 to 3, and see it fail.

## 1. Quiet searches

- [x] 1.1 Add `verbose=0` to `HoldoutSearch` and `CVSearch`, with docstrings, checked by `fit` and passed to Ray (D1), and leave it out of the recorded settings (D2). Verify with tests of the scenarios of "Progress output", of `CVSearch`, and of the recorded settings, with `np.int64(1)`, `1.0` and 3 as values. `test_locations_are_printed_first` needs `verbose=1`, as it looks for Ray's first line about a trial
- [x] 1.2 Add it to `docs/api.md`, with what it prints and how to follow a long search. Update "20 constructor parameters" in `docs/design-notes.md`. Verify that `tests/test_docs.py` passes, and that `docs/api.md` shows it in both signatures

## 2. The best trial

- [x] 2.1 Add `best_index_` to both searches, with docstrings (D3). Verify with tests of failed, pruned and equal trials, and of the fold scores of `CVSearch`
- [x] 2.2 Add it to `docs/api.md`, and use it in `examples/small_data.py`. Verify that both tests, `tests/test_docs.py` and `tests/test_examples.py`, pass, and that `docs/api.md` names it for both searches

## 3. Sessions of one model

- [x] 3.1 Add `estimator=None` to `find_sessions` (D4). Verify with tests of its four new scenarios, and that it still doesn't import Ray
- [x] 3.2 Add it to `docs/api.md` and `README.md`, with when a `data_label` is still needed, and use it in `examples/monthly_retraining.py`. Update the signature in `docs/design-notes.md`. Verify that `tests/test_docs.py` and `tests/test_examples.py` pass

## 4. What stays as it is

- [x] 4.1 Explain the points of D5 where a user meets them: "Starting from earlier sessions" in `docs/api.md`, "Retraining" in `README.md`, and the quick starts. In `monthly_retraining.md`, replace "The result comes last" with how to follow a long search: `verbose=1`, or MLflow. Verify that `sphinx-build -W` passes, and that no page still says that Ray prints hundreds of lines
- [x] 4.2 Add the new names to `CHANGELOG.md`, remove what is built from `docs/backlog.md`, keep the guided start of short `warm` searches there, and add this change to `docs/openspec-brief.md`. Say in `benchmarks/README.md` that its results are from before this change, which doesn't alter training. Verify that `tests/test_docs.py` passes

## 5. Checks

- [x] 5.1 Have a Claude subagent and Kimi review the diff independently. Fix valid findings and repeat until neither has a valid blocker or important one. **Stop and ask** if a finding would change a decision above, or how models train
- [x] 5.2 Run the whole suite here, and with `tests/test_gpu.py` on the computer with two GPUs. Verify that all pass and that no GPU test was skipped
- [x] 5.3 Build the wheel, install it with LightGBM in a new environment outside the repository, and run `examples/monthly_retraining.py` there. Verify that it finishes, and prints fewer than 100 lines
- [ ] 5.4 Open a pull request that lists the rejected findings and why. Verify that CI passes

## Workflow follow-up

- The user merges the pull request.
- Archive this change, then go on with the TestPyPI rehearsal in the follow-up of `prepare-release`.
