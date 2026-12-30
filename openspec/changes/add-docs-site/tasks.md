# Tasks

Start after groups 1 to 3 of `prepare-release`, and finish before its group 4.

## 1. Quick starts

- [x] 1.1 Add `tests/test_examples.py` (D3) and `examples/monthly_retraining.py` (D2). Verify that the test passes, that it fails if the script raises an error, and that `greedy` retrains at least two configs
- [x] 1.2 Add `examples/small_data.py` and its test. Verify that it prints the spread between folds
- [x] 1.3 Add `examples/neural_net.py` and `examples/my_nets.py`, and their test. Verify that it passes with the group `nets` installed, and that the test is skipped without it
- [x] 1.4 Add `examples/your_own_library.py` and its test. Verify that `check_steps` reports matching predictions and steps
- [x] 1.5 Time every script on the laptop with nothing next to it. Verify that each takes at most about 30 seconds. **Tell the user** which parts of the API were awkward to use, before going on

## 2. Site

- [x] 2.1 Add the group `docs`, `docs/conf.py` and the pages "Home", "Which mode?", "API" and "Benchmark" (D4). Verify that `sphinx-build -W` succeeds, and that no internal page is in the output
- [x] 2.2 Add a page for every quick start, and the test that every script except `my_nets.py` has a page and a test. Verify that the test fails for a script without a page
- [x] 2.3 Look at every page in a browser, in light and dark and at a phone's width. Verify that tables and code are readable and that links work. **Agree on the text of the home page with the user**

## 3. CI and package

- [ ] 3.1 Add the site's build to `ci.yml`, and `docs.yml` for publishing (D5). Verify on a pull request that the build passes and that a broken link between pages fails it. Verify after merging that `docs.yml` builds the site and skips publishing, as the repository is private
- [x] 3.2 Add the link to the site to `README.md` and `pyproject.toml`, and the quick starts to `CHANGELOG.md`. Verify that `twine check --strict` passes
- [ ] 3.3 Add this change to `docs/openspec-brief.md`. Verify that the full suite passes in CI and that `git diff` shows no change in `src/` since `c785410`

## Workflow follow-up

- Archive this change, then go on with group 4 of `prepare-release`.
- Once the repository is public: turn on GitHub Pages with "GitHub Actions" as its source, run `docs.yml`, and open the site. Do this before tagging 0.1.0.
