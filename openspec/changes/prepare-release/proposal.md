# Proposal

## Why

All planned features are built, but rehone can't be released yet. Nothing runs the tests automatically, the
PyPI page would have dead links and no install instructions, and the source distribution ships the project's
internal plans.

## What Changes

- **CI on GitHub:** the CPU tests on Python 3.11 and 3.14, the same tests with the lowest allowed versions, and
  a check of the built package.
- **A release workflow** that publishes to TestPyPI on request, and to PyPI when a version is tagged.
- **Package metadata:** author, URLs, classifiers, and a lower bound for `numpy`. It has none, so
  the lowest allowed versions don't install: uv picks `numpy` 1.3.0 and fails to build it.
- **A smaller source distribution:** the package and its changelog. Today it also has the tests,
  `openspec/`, the design notes and `uv.lock`.
- **`README.md` for users:** install instructions, what the benchmark found near the top, what is untested, and
  links that work on PyPI. The paragraph "Status: early" goes.
- **`docs/api.md` for users:** without the notes on which change added what.
- **`CHANGELOG.md`,** which says that the API may change before 1.0.
- **Version 0.1.0,** after the release checks pass, including the GPU tests.

### Decisions made for this change

These are proposals until the user has reviewed them.

| Question | Decision |
|---|---|
| Does it need a spec? | No (`skip_specs`). It changes nothing that the package does |
| May it change `src/`? | **No.** The benchmark's results hold a hash of that code, and a new full run takes about 18 hours |
| Which Ray versions? | 2.55 and up, as now. CI tests the lowest and the locked version, 2.61, which settles "more than one Ray minor version" in the design notes |
| A test with several machines? | **Not for 0.1.0.** `README.md` says that it is untested. It stays in the backlog |
| Who is named as author? | The name only, no email address |
| Who publishes? | **The user.** This change ends with a commit that is ready to tag |

### Out of scope

- Making the repository public, setting up PyPI, tagging and publishing. They are listed as follow-up in
  `tasks.md`, since they can't be undone or need the user's accounts.
- New features, fixes in `src/`, and everything in `docs/backlog.md`.
- GPU tests in CI, a documentation site (the change `add-docs-site`), a conda package, and tests on macOS or Windows.

## Capabilities

### New Capabilities

None.

### Modified Capabilities

None.

## Impact

- **New:** `.github/workflows/ci.yml`, `.github/workflows/release.yml`, `CHANGELOG.md`.
- **Changed:** `pyproject.toml`, `uv.lock`, `README.md`, `docs/api.md`, `docs/design-notes.md`,
  `docs/openspec-brief.md`, `docs/backlog.md`, `tests/test_docs.py` and the instructions in `tests/test_remote.py`.
- **Users:** `numpy` below 1.26 is no longer allowed. No API changes.
- **GitHub:** while the repository is private, CI uses the account's included minutes.
