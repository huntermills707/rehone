# Tasks

## 1. Package

- [x] 1.1 Add author (name only), URLs and classifiers to `pyproject.toml`, and list what goes into the source distribution (D3). Verify that `uvx twine check --strict` passes, and that the archive holds only `src/`, `pyproject.toml`, `README.md`, `LICENSE` and what the build adds, such as `PKG-INFO`
- [x] 1.2 Set `numpy>=1.26` (D2) and add the group `remote` (D1), with the new instructions in `tests/test_remote.py`. Verify that the full suite passes on Python 3.11 with the lowest allowed versions, installed as in D1

## 2. Pages for users

- [x] 2.1 Rewrite the start of `README.md`: what it is for, `pip install rehone`, with `lightgbm` for the first example, what the benchmark found (D6), and what is untested (a cluster of several machines, macOS, Windows). Remove "Status: early". Verify every number against `benchmarks/README.md`. **Agree on the wording with the user**
- [x] 2.2 Make the links in `README.md` full addresses, and add the test of D4. In "Which mode?", replace "as below" with a link to "Comparing with an incumbent", as the site will show that section alone. Verify that the test fails for a relative link, a missing file and a missing heading
- [x] 2.3 Remove the notes for developers from the start of `docs/api.md`, including the column "Added by". Verify that `tests/test_docs.py` passes
- [x] 2.4 Add `CHANGELOG.md` with 0.1.0: what is in it, and that the API may change before 1.0. Add it to the source distribution. Verify that it is in there, and that every name in `rehone.__all__` and `challenger` is mentioned

## 3. CI and release workflow

- [x] 3.1 Add `.github/workflows/ci.yml` with the jobs of D1 and one that builds the package and runs `twine check --strict`. Verify on a pull request that all jobs pass, that only GPU tests are skipped in `test`, and that `lowest` prints Ray 2.55.0
- [x] 3.2 Run CI three times on the same commit, and fix tests that fail only sometimes. Verify that three runs in a row pass. **Stop and ask** if that needs a change in `src/`
- [x] 3.3 Add `.github/workflows/release.yml` (D5). Verify with `actionlint`, and by running its check of tag and version locally with a matching and a different tag. Publishing itself is tried in the follow-up

## 4. Release checks

Start after the change `add-docs-site`, which adds examples and a site.

- [x] 4.1 Build the wheel. **Stop and ask the user** to use it in a project of their own: `fresh`, then `warm` or `greedy` on newer data, then `challenger`. The API is cheapest to change now. Go on when they say so
- [x] 4.2 Update the lock file and set the version to 0.1.0. Verify that CI passes on that commit
- [x] 4.3 Run the whole suite and `tests/test_gpu.py` on the computer with two GPUs, on that commit. Verify that all pass and that no GPU test was skipped. Remove afterwards what the runs left there
- [x] 4.4 Build the wheel again, as the one of 4.1 has the old version. Install it and LightGBM in a new environment outside the repository, and run `examples/monthly_retraining.py` there. Verify that it finishes, and that `find_sessions`, called from the same folder, lists its sessions
- [x] 4.5 Update `docs/openspec-brief.md`, `docs/design-notes.md` and `docs/backlog.md`: this change built, several Ray versions supported, the test with several machines after 0.1.0. Verify that `git diff` shows no change in `src/` since `c785410`

## Workflow follow-up

For the user, in this order. If `src/`, `tests/` or a dependency changes on the way, repeat 4.2 to 4.4. For other changes to `pyproject.toml`, 4.2 and 4.4 are enough.

- Archive this change.
- Decide whether the history may be public as it is, with your email address in every commit. Changing that later is much harder.
- Make the repository public, and publish the site (see `add-docs-site`).
- On TestPyPI, register `release.yml` as a pending trusted publisher with the environment `testpypi`.
- Rehearse: on a branch that only sets the version to `0.1.0.dev1`, start `release.yml` by hand. Then install it in a new environment, with the dependencies from PyPI, as the `numpy` on TestPyPI is too old. Use Python 3.14, as Ray has no wheels for 3.15 yet. Afterwards delete the branch:
  - `uv venv -p 3.14`
  - `uv pip install -r pyproject.toml lightgbm`
  - `uv pip install --no-deps --default-index https://test.pypi.org/simple/ rehone==0.1.0.dev1`
  - `python <repository>/examples/monthly_retraining.py`, from an empty folder, as it writes `mlflow.db` there
- On GitHub, create the environment `pypi` and allow only tags `v*` in it, so that no branch can publish.
- On PyPI, register `release.yml` with the environment `pypi`. That doesn't reserve the name, so publish soon after.
- Set the date in `CHANGELOG.md`, wait for CI, tag that commit `v0.1.0` and push the tag.
