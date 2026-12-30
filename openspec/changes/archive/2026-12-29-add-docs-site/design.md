# Design

## Context

See `proposal.md` for the reasons. What was tried out while planning, on 2026-12-29:

- **Sphinx 9.2 with MyST and Furo** builds `docs/api.md` and `benchmarks/README.md` unchanged, in about 2 seconds, without
  warnings. Including "Which mode?" from `README.md` works too, but warns about its relative link to the
  benchmark. `prepare-release` makes those links full addresses.
- **Sketches of two quick starts ran from a script** on the laptop: monthly retraining in 17 seconds, a made-up library in
  11. The one for a net was not tried, as torch wasn't installed.
- **In the monthly sketch, `greedy` had only one config to retrain.** Pruning had stopped most trials of its parents, and only
  completed trials can be reused. `README.md` explains this; a quick start has to deal with it.

## Goals / Non-Goals

**Goals:**

- Each text and each example exists once. Pages include files instead of repeating them.
- Someone can copy a quick start, run it, and then put in their own data.

**Non-Goals:**

- Showing that a mode gives better models. That is the benchmark's job, and small synthetic data can't.

## Decisions

### D1: Scripts, included in the pages

Each quick start is a file in `examples/`. Its page has a short introduction, the whole script through
`literalinclude`, and what to notice in the result.

- **Alternative, notebooks:** stored output goes out of date, and changes are hard to review. A net's module can't be
  defined in a notebook anyway, as Ray's processes couldn't load it.
- **Alternative, `sphinx-gallery`:** runs Ray during every build of the site, and adds a dependency.

### D2: What the scripts have in common

- Synthetic data, made in the script. In the monthly one, it changes from month to month.
- Few trials, for at most about 30 seconds on a laptop. A comment says to use more on real data.
- Default locations, as a new user has them: MLflow's files land in the folder where the script is run, and Ray's trial files in
  `~/ray_results`. The first quick start's page says so.
- They end by printing a result, and make no claim about which mode is better.
- `monthly_retraining.py` sets `enable_pruning=False` on the first search and says why, so that `greedy` and `warm` have
  configs to choose from.

### D3: Tests run the scripts in a process of their own

`tests/test_examples.py` runs each file with this Python, in an empty folder, and checks that it succeeds and what it
prints. Running them with `exec`, as `tests/test_docs.py` does, would miss mistakes that users meet, such as a net's
module that Ray can't find.

- Each has a time limit. The test sets `RAY_STORAGE` and `RAY_TMPDIR`, so that no trial files land in the home folder, and
  `RAY_OVERRIDE_RESOURCES='{"CPU":2}'`. That last one isn't public in Ray; without it, the scripts just use every CPU.
- A script whose library is missing is skipped, as in the other tests. The CI job `test` installs them all.
- A test checks that every script in `examples/` has a test and a page, except the helper `my_nets.py`.

### D4: Few pages, few tools

| Page | Content |
|---|---|
| Home | What rehone does, how to install it, and links to the quick starts |
| Quick starts | One page each |
| Which mode? | That section of `README.md`, included |
| API | `docs/api.md` as it is |
| Benchmark | `benchmarks/README.md`, included |

- **Sphinx, `myst-parser` and `furo`,** in a group `docs`. No `autodoc`: `docs/api.md` is written by hand, and a second
  description would drift from it.
- **`conf.py` lists the internal pages in `exclude_patterns`:** design notes, backlog, brief and prototypes.
- **The home page says "retrain", not "continued training".** rehone trains from scratch and reuses the earlier
  hyperparameters, not the earlier model.

### D5: GitHub Pages, from `main`

CI builds the site on every pull request with `sphinx-build -W`. `docs.yml` builds and publishes it when started by hand
or on a push to `main`. Publishing is skipped while the repository is private.

- **Alternative, Read the Docs:** shows a version for every release, but needs another account and configuration.
  It can come later if old versions matter.
- **Python 3.13 for the build,** which the current Sphinx needs. The lock file may hold an older Sphinx for 3.11.
- **`README.md` keeps its links to GitHub** and gets one link to the site, so that `prepare-release` stays valid.

### Left out of the reference implementation

Its demo with data, runs and deploy profiles. A quick start should be one file that runs anywhere.

## Risks / Trade-offs

- **The examples make CI slower**, by about a minute on a laptop's speed and more on GitHub's machines → Few trials. If it
  matters, split the suite into jobs that run at the same time.
- **Headings are used as markers:** "Which mode?" is cut out of `README.md` between two of them → If one is renamed, the build
  warns, and so fails.
- **An example shows an awkward spot in the API** → That is partly the point. Write it down, and ask before changing `src/`.
- **The link to the site is dead until it is published** → Publish it before tagging 0.1.0.
