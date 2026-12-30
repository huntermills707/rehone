# Design

## Context

See `proposal.md` for the reasons. What shapes the approach:

- **The suite is heavy.** It starts Ray clusters, MLflow servers and `uv run` scripts. In 5 parallel groups on the
  laptop it takes about 4 minutes, and tests in `test_interrupts.py` fail when the computer is overloaded.
- **Tests skip silently** when a library is missing: LightGBM, XGBoost, imbalanced-learn, skorch, torch, boto3, moto
  or uv. A green run can therefore have tested little.
- **`tests/test_docs.py` runs the examples** in `README.md` and `docs/api.md`, and finds them by their headings.
- **The package already builds,** and `twine check` passes on it.

## Goals / Non-Goals

**Goals:**

- A mistake that breaks an allowed version, the package or a link is found before a release.
- A release is one tag, without a stored password.

**Non-Goals:**

- A fast CI. Splitting the suite into groups can come later, if waiting becomes a nuisance.
- A lint or type check. The project has no agreed rules for either.

## Decisions

### D1: Three test jobs, on pull requests and pushes to `main`

| Job | Python | Installed |
|---|---|---|
| `test` | 3.11 and 3.14 | The locked versions, with all groups |
| `lowest` | 3.11 | The lowest allowed versions, without model libraries |

- **boto3 and moto become a group, `remote`.** They are passed by hand with `--with` today, which CI and people
  would both have to remember.
- **`lowest` installs in two steps:** `uv pip install --resolution lowest-direct -r pyproject.toml`, then the package
  with `--no-deps`. Installing the built wheel in one step makes its dependencies indirect, and uv then takes their
  newest versions. pytest is installed separately, or it would be the lowest one too.
- **Each job prints its versions and skipped tests** (`-rs`). In `test`, only the GPU tests may be skipped.
- **Each job runs pytest once, without parallel groups,** as GitHub's machines have few cores. It gets a time limit of
  60 minutes, so that a hanging Ray doesn't use up the account's minutes.
- **Left out:** 3.12 and 3.13, as the versions on both sides are tested. The classifiers name all four.

### D2: `numpy>=1.26`

The first version with wheels for Python 3.12. With it, the lowest versions resolve on Python 3.11 to Ray 2.55.0,
MLflow 3.9.0, Optuna 4.6.0 and scikit-learn 1.6.0. Whether the suite passes with them is checked in task 1.2.

- **Alternative:** 1.23.2, the first for Python 3.11, also resolves. It is older than anyone needs.

### D3: The source distribution lists what goes in

`only-include` in `pyproject.toml`, with `src` and `CHANGELOG.md`. Hatchling adds `pyproject.toml`, `README.md` and
`LICENSE` itself. A list of what stays out, as now, lets every new folder in.

- **No tests in it:** they read `README.md`, `docs/`, `benchmarks/` and soon `examples/`, so most of the repository
  would have to come along. Whoever wants to run them can clone it.

### D4: Links in `README.md` are full addresses on GitHub

They point to `https://github.com/huntermills707/rehone/blob/main/...`. A test in `tests/test_docs.py` checks
that `README.md` has no relative link, and that the file and heading behind each such address exist here.

- **Alternative:** `hatch-fancy-pypi-readme` can rewrite links while building, and point them to the version's tag.
  That is one more build dependency. The cost of leaving it out: the PyPI page of an old version links to today's docs.

### D5: Publish from GitHub, without a token

`release.yml` builds, checks and runs `uv publish` with PyPI's trusted publishing.

- **Started by hand,** it publishes to TestPyPI. **Started by a tag `v*`,** it publishes to PyPI, and first
  checks that the tag matches the version in `pyproject.toml`.
- **Two GitHub environments,** `testpypi` and `pypi`. Only the job that publishes gets `id-token: write`.
- **The rehearsal uses a version of its own,** `0.1.0.dev1`, from a branch that changes nothing else. TestPyPI, like PyPI,
  never takes changed files for a version it has, so a mistake found with 0.1.0 would use that version up.
- **It doesn't run the tests.** The tagged commit must have passed CI, which the follow-up list says.
- **Alternative:** `uv publish` from the laptop with a token. Fewer files, but a password to keep, and nothing shows
  which commit a release was built from.

### D6: What `README.md` says first

The benchmark's clearest results, with their limits: `greedy` took about 40% of the time of `fresh`, and was 4 to 5% worse
where the data shifted. Comparing the new model with the old one beat both always searching and never searching.
`warm` is described as equal to `fresh` for 8 to 13% fewer seconds, not as a speed-up. Every number must be in
`benchmarks/README.md`. The user agrees to the wording, as in `add-benchmark`.

### Left out of the reference implementation

Its Kubernetes and remote-test scripts, deploy profiles and demo. They test a deployment, which is the user's job
here, and rehone's own tests already start a separate cluster, an MLflow server and S3-style storage.

## Risks / Trade-offs

- **Tests that depend on timing may fail on GitHub's machines** → Run CI three times before relying on it. Fix a flaky test
  by waiting for an event, as in `fde2d79`. Don't add automatic retries, which would hide real failures.
- **Ray may ask for an authentication token** on a new machine, as it did in containers on the GPU computer →
  If so, run `ray get-auth-token --generate` before pytest.
- **CI tests the locked versions, not the newest** → Users get the newest, and `numpy` is already one version
  behind. Update the lock file before every release (task 4.2).
- **A version on PyPI can't be replaced,** only hidden → TestPyPI first, installed and used from there.
- **One run of the suite may take more than 60 minutes on GitHub,** where private repositories get only 2 CPUs → Look at the
  first run in task 3.1, and split the job if it comes close.
- **The GitHub links are dead for others while the repository is private** → It becomes public before publishing.
- **Going public shows the whole history,** including `openspec/` and the author's email address in all 86 commits → The
  user decides beforehand. A text search of the history found no local network address, home folder or real
  password. It was not a full secret scan.
