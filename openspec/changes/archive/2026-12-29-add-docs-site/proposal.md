# Proposal

## Why

rehone is simple to use, but its documentation is one long `README.md` and an API page. A new user has no complete
script to start from. Writing some also tries out the API before the first release, while it is cheap to change.

## What Changes

- **Four quick starts in `examples/`,** complete scripts that run in seconds without downloads:

| Script | Shows |
|---|---|
| `monthly_retraining.py` | LightGBM: `fresh`, then `warm` and `greedy` on newer data, then `challenger` |
| `small_data.py` | `CVSearch` with a random forest |
| `neural_net.py`, with `my_nets.py` | A skorch net, with its module in its own file |
| `your_own_library.py` | `Resume` and `check_steps` for a library that rehone doesn't know |

- **Tests that run these files as a user would,** so CI fails when an example breaks.
- **A Sphinx site:** a home page, the quick starts, "Which mode?", the API and the benchmark.
- **CI builds the site** and fails on any warning. A workflow publishes it to GitHub Pages, once the repository
  is public.
- **A link to the site** in `README.md` and the package metadata.

### Decisions made for this change

| Question | Decision |
|---|---|
| Part of `prepare-release`? | **No, a change of its own** (user). It comes after groups 1 to 3 there and before group 4, the release checks |
| Which quick starts? | **The four above** (user) |
| Notebooks? | No: scripts that the pages include. Proposed, see the design |
| Where is the site? | GitHub Pages. Proposed, see the design |
| Does it need a spec? | No (`skip_specs`). It changes nothing that the package does |
| May it change `src/`? | **Not without asking.** The benchmark's results hold a hash of that code, and a new full run takes about 18 hours |

### Out of scope

- Hosting while the repository is private, several versions of the site, and a domain of its own.
- API pages generated from docstrings. `docs/api.md` stays the one description of the API.
- The design notes, the backlog and the OpenSpec brief on the site.
- Examples on a GPU, a cluster or S3.
- Rewriting `docs/api.md`, or removing its short examples.

## Capabilities

### New Capabilities

None.

### Modified Capabilities

None.

## Impact

- **New:** `examples/`, `tests/test_examples.py`, `docs/conf.py`, the site's pages in `docs/`, and
  `.github/workflows/docs.yml`.
- **Changed:** `pyproject.toml` and `uv.lock` (a group `docs` and a URL),
  `.github/workflows/ci.yml`, `README.md`, `CHANGELOG.md`, `docs/openspec-brief.md`.
- **Users:** no new dependencies.
