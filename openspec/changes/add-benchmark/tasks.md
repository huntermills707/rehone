# Tasks

## 1. Data and pilot

- [x] 1.1 Add `benchmarks/data.py` with the five datasets (D1). Verify that every month's training, validation and test rows follow each other in time and don't overlap, that no column gives the target away, and that a seed gives the same synthetic data twice
- [x] 1.2 Pilot for the shift, with fixed random configs and without rehone. Verify for LightGBM that the first month's config loses at least 3% in the last month on `shifting`, and nothing noticeable on `steady`. Do the same for nets, with fewer rows over time as a second try. Write down all shifts tried. **Stop and ask** if LightGBM's doesn't show it
- [x] 1.3 Add `benchmarks/nets.py`, and measure one net session on the CPU and on a GPU. Use the faster one

- [x] 1.4 From the pilot, estimate the spread between seeds for each model, and check that 30 seeds can answer D4. **Stop and ask** if it can't

## 2. The benchmark

- [ ] 2.1 Add `benchmarks/run.py` with the arms and settings of D2 and D3. Verify with `--quick` that every arm has a result for every month, that running it twice gives the same losses, that a finished job is skipped, that no arm uses another one's sessions, and that the costs match a count by hand
- [x] 2.2 Add `benchmarks/analyze.py`. Verify on made-up results with a known difference that it finds it, and that it reports a missing job instead of leaving it out
- [x] 2.3 Leave `benchmarks/` out of the source distribution, and its results out of git. Verify by building the package
- [ ] 2.4 Commit the scripts and the questions of D4 before the full run, so that both can be seen to come first

## 3. Results

- [ ] 3.1 Run 30 seeds of everything, and one seed alone for the seconds. Verify that no job failed or is missing
- [ ] 3.2 Write `benchmarks/README.md`: the answers to D4 first, then the tables for every dataset and model, the shifts tried, what the benchmark can't say, versions, hardware, and how to repeat it. Verify every number against the output of `analyze.py`
- [ ] 3.3 Say in `README.md` when each mode is worth it, and when to just retrain, with a link. **Agree on the wording with the user**
- [ ] 3.4 Update `docs/design-notes.md` and `docs/openspec-brief.md`: change 6 built, and what is left before the first release. Verify that nothing left contradicts the results
