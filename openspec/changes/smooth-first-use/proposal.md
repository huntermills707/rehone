# Proposal

## Why

Writing the quick starts showed what is awkward for a new user: Ray's progress buries the result, the best trial is
hard to look up, and `find_sessions` mixes the sessions of different models. The API is cheapest to change before
0.1.0 is on PyPI.

## What Changes

- **`verbose=0` on both searches,** passed to Ray. By default a search no longer prints Ray's progress. 1 gives what was
  printed so far, and 2 more. A search of 8 trials printed 21 lines with 0, 218 with 1 and 332 with 2.
- **`best_index_`** on both searches, as in sklearn: the position of the best trial in `cv_results_`, also when
  trials failed.
- **`find_sessions(estimator=model)`** lists only sessions that searched the same type of model or pipeline.
- **Documentation and examples** use these three, show `data_label` earlier, and explain what stays as it is: decimal
  `steps`, how to leave configs for a later search, `warm` with 10 trials or fewer, and what a neural net needs.

### Decisions made for this change

| Question | Decision |
|---|---|
| Which backlog items come before 0.1.0? | **Only these** (user) |
| Quiet or as before by default? | **Quiet, `verbose=0`** (user). A long search shows no progress unless asked |
| May it change `src/`? | **Yes** (user), but not how models train or how configs are chosen, so the benchmark's findings stand |

### Out of scope

- Guiding a short `warm` search sooner. It changes which configs are tried, so the benchmark would need a new run of
  about 18 hours. The documentation explains it instead.
- A progress display of rehone's own.
- The other items in `docs/backlog.md`.

## Capabilities

### New Capabilities

None.

### Modified Capabilities

- `holdout-search`: the parameter `verbose`, and `best_index_` in the results.
- `cv-search`: the same two.
- `session-reuse`: `find_sessions` can filter by the type of model.
- `session-recording`: `verbose` is not among the recorded settings.

## Impact

- **Code:** `src/rehone/search.py`, `_trials.py` and `_seeds.py`, under 60 new lines. No new dependency.
- **API:** additions only. What a search prints by default changes.
- **Documentation:** `README.md`, `docs/api.md`, `docs/design-notes.md`, `docs/backlog.md`, `docs/openspec-brief.md`, the
  quick starts, `examples/` and `CHANGELOG.md`.
- **Benchmark:** its recorded hash of the code no longer matches. The results stay, but new runs can't be mixed with them.
