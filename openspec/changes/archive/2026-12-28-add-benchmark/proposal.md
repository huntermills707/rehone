# Proposal

## Why

rehone promises faster retraining, and nobody knows yet when searching again is worth it at all. In the
first benchmark, with the package it grew out of, retraining the first month's config every month did as
well as 60 new trials on both real datasets, and was the cheapest. Before the first release, users should
be able to read when to use `fresh`, `warm` or `greedy`, and when just to retrain.

## What Changes

- A folder `benchmarks/` with a script that plays months of retraining, one that sums up the results, and
  a page with the results and how to repeat them.
- Data where the best config is made to change, and the same kind of data where it isn't, next to three
  public datasets sorted by time.
- LightGBM and a skorch net.
- A short section in `README.md` that says when each mode is worth it, whatever the result is.

### Decisions made for this change

| Question | Decision |
|---|---|
| What should it find out? | **When searching again is worth it** (user), also if the answer is "just retrain" |
| Which data? | **Synthetic and public real data** (user) |
| Which models? | **LightGBM and a net** (user) |
| How many trials? | **30 for now** (user). A number people would really use is the aim, so one new search a month has 100 |
| When is the quality "the same"? | **Less than 1% worse than `fresh`** (user), for this first benchmark |
| How many seeds? | **30** (user), run overnight on the computer with GPUs |
| Where does it live? | **In the repository, not in the package** (user). Raw results stay out of git |
| Does it need a spec? | No (`skip_specs`). It changes nothing that the package does |

### Out of scope

- Comparing rehone with other libraries, or its models with other models.
- `CVSearch`, XGBoost, and clusters of several machines.
- Changing rehone. What the benchmark shows to be wrong or slow becomes a change of its own.
- Running it automatically, or as part of the tests.

## Capabilities

### New Capabilities

None.

### Modified Capabilities

None.

## Impact

- **Code:** new files under `benchmarks/`, about 300 lines (a guess), and a line each in `pyproject.toml` and `.gitignore`. They use the public API.
- **Docs:** `README.md`, `docs/design-notes.md`, `docs/openspec-brief.md`.
- **Dependencies:** none new. It uses the groups `integrations` and `nets`.
- **Package:** `benchmarks/` is left out of the source distribution.
