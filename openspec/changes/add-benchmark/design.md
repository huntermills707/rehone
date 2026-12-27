# Design

## Context

The first benchmark is in `../small_ml_hpo/benchmarks` (`drift_benchmark.py`, `analyze.py`). Its results
are in `docs/design-notes.md`. It replaced Ray by a loop, as a trial took 20 s; rehone doesn't need that.

Looked at again, its raw data shows by how much the first month's config lost against 60 new trials in a
later month, in % of the loss of LightGBM's defaults:

| Dataset | Loss of the first month's config, against 60 new trials |
|---|---|
| Bike rentals | 0.5% lower |
| Electricity | 2.7% lower |
| Synthetic | 2.5% higher |

So on the real data nothing went stale, and no mode could show a benefit.

Tried for this plan, with small scripts:

| Finding | Consequence |
|---|---|
| **LightGBM:** if the data turns from fine structure with little noise to a simple, noisy signal, the first month's config ends up worse than the best of 40 new ones by 7% of the defaults' loss, and 2% worse than the defaults themselves (5 seeds, worse than the new ones in each). While the data stays the same, it loses nothing | Use this for the synthetic data (D1) |
| **A net** on the same data: the first month's config stays within 1% on average (4 seeds, 12 configs). Between configs there was 12 to 14% | This shift doesn't show anything for nets. Try others first (D1, task 1.2) |
| 20 LightGBM trials of 300 trees on 3000 rows, one at a time: `fresh` 6.4 s, `warm` 4.5 s, `greedy` 3.3 s. The first session takes 12 s more, to start Ray | Run it through Ray as users do |
| With pruning, 2 of 20 trials completed, so `greedy` had 2 configs to reuse, not 3 | Report it. That is how the defaults work |
| OpenML has `beijing_pm` (ID 46285): 41,757 hourly rows with 12 columns | The third real dataset |

| At 20 trials in the first benchmark, 10 seeds gave `warm` against `fresh` an interval of ±0.9 to ±2.6% per dataset, and ±1.5% over all three | Ten seeds can't show "less than 1%" (D3) |
| rehone trains LightGBM in chunks, and `keep` in one go. Over 48 configs the chunks' loss was 0.1% lower on average (standard error 0.2), and up to 3% off either way for one config | No bias to correct, but some noise |

## Goals / Non-Goals

**Goals:**

- A clear answer, with its uncertainty, for data where configs go stale and data where they don't.
- Others can repeat it with one command.

**Non-Goals:**

- Showing rehone in a good light. The comparisons are fixed before the full run, and all are reported.
- Speaking for all data. Five datasets can't.

## Decisions

### D1. Data

Every dataset is a row of 9 months. In each, models train on past rows, validate on the next ones, and
are tested on later ones.

| Dataset | Kind |
|---|---|
| `steady` | Synthetic. New rows from the same source every month |
| `shifting` | Synthetic. The source moves step by step from fine structure to a simple, noisy signal |
| `bike`, `electricity` | As in the first benchmark, so that the two can be compared |
| `beijing` | Hourly air pollution. Its first use here |

`steady` and `shifting` share one function with one parameter. **The shift is chosen in a pilot that looks
only at fixed random configs,** without rehone: the first month's config has to lose at least 3% in the last
month, against the best of the new ones. Both are chosen on validation rows and compared on test rows, with
seeds that the full run doesn't use. For nets, the pilot tries fewer rows over time as well. If no
simple shift does that for nets, they run on the same data as LightGBM, and the results say that nothing
went stale.

*Alternative:* pick real datasets on which `warm` does well. That would decide the result in advance.

### D2. What is compared

| Arm | Every month |
|---|---|
| `default` | The model's own defaults, no search. All losses are divided by its loss |
| `keep` | The best config of month 0, trained again with a plain `fit` on the training and validation rows, without rehone. **The one to beat** |
| `fresh` | A new search, 30 trials |
| `warm` | 30 trials, with up to 3 configs from its own last three sessions |
| `greedy` | Up to 3 configs from its own last three sessions |
| `reference` | A new search with 100 trials: how much there was to gain, and what 30 trials miss |

All start from the same session in month 0. An arm uses only its own sessions. `greedy` therefore never sees
a config that month 0 didn't try, as in real use without a new search.

**`checked`** is one more arm that trains nothing. Each month, `challenger` compares that month's `warm` model
with that month's `keep` model, on the earlier half of the test rows, and the better one is used. The choice
doesn't affect later months. `checked` is scored on the later half, and so are `warm` and `keep` when compared
with it. Everything else uses all test rows. It costs as much as `warm` and `keep` together. Relative gains are
stored, so other values of `min_gain` can be tried without a new run.

### D3. Settings

- The defaults of `HoldoutSearch` wherever possible, as users get them. Exceptions: `n_trials` of `reference`, `n_seeds`,
  `random_state`, `max_concurrent_trials=1`, which makes a run repeat exactly, and `grace_period=3` for
  nets of 30 epochs, as the docs advise.
- **30 trials** is the default of `HoldoutSearch`. Optuna's README mostly shows 100, and its docs recommend 100 to
  1000 for TPE, so `reference` has 100.
- LightGBM has 300 trees at most, and seven parameters are searched, as in the first benchmark. For the net:
  learning rate, width, dropout, weight decay and batch size.
- **30 seeds** per dataset. By the spread in the first benchmark, this gives about ±0.5 to ±0.8% over all datasets,
  instead of ±1.0 to ±1.5% with 10. A seed changes the synthetic data, the random configs and the models.
- **Scores:** RMSE for regression and log loss for classes, passed as `scoring`. Without it, rehone would use R² and
  accuracy.
- `random_state` differs by seed and month. With its parent's seed, `warm` would try the same random configs again.
- LightGBM gets `subsample_freq=1`, or `subsample` would do nothing. The `default` net is one fixed config, written
  down before the full run.
- For nets, `data.py` scales the features and a regression target by the training rows. In a
  `TransformedTargetRegressor`, rehone doesn't recognise the model and would not prune.
- **Cost** is counted in boosting rounds, or in gradient updates for nets, including the final fit, since that doesn't depend on
  what else the computer does. Seconds come from a separate run of one seed with nothing next to it.

### D4. Fixed before the full run

1. **Main question:** is `warm` better than `keep` in the last three months of `shifting`, and over all months of
   the other datasets? `keep` against `fresh` is also shown month by month, to see when a config goes stale.
2. **Minimum promise:** is the loss of `warm` and `greedy` less than 1% above that of `fresh`, at a lower cost?
3. **`checked`:** is its average loss less than 1% above that of `warm` or `keep`, whichever has the lower average?

Differences are ratios of losses, averaged over the months of a seed. Questions 2 and 3 are answered for each
model over all five datasets, with equal weight; every dataset is shown as well. With 95% t intervals over the
seeds, the answer is **yes** if the whole interval is below 1%, **no** if it is all above, and otherwise
**undecided**, which is not a yes.

On the real datasets, a seed changes only the search, so the intervals cover its luck and not the choice of
data. The two models are reported apart. What is noticed only afterwards is called that.

### D5. Files

- `benchmarks/data.py`: the five datasets. Downloads go to a folder the user names.
- `benchmarks/run.py`: one process per dataset, model and seed, several at once. A finished job isn't run
  again, so an interrupted run can go on. `--quick` runs 5 months with 1 seed, enough to use three earlier sessions.
- `benchmarks/analyze.py`: the tables, from the raw results.
- `benchmarks/nets.py`: the net's module, which must be in a file.
- `benchmarks/README.md`: results, versions, the computer's hardware, and the commands.

The full run takes about 6 hours for LightGBM and 9 for the nets, with 4 jobs at once (guesses from the times
above). It can run on the computer with GPUs, overnight if need be. Nets this small probably train faster on
the CPU; task 1.3 measures it.

### Left out of the reference implementation

| Template | Why it is left out |
|---|---|
| Running trials without Ray, and checking that against Ray | Ray's overhead is small now, and part of what users get |
| Several budgets for every arm (5, 10 and 20 trials) | Three times the work. Only a new search is run with two, 30 and 100 |
| A second `fresh` with other startup trials | The better of two isn't what a user gets |
| `warm` from the last session only | One `warm` answers the question |
| The model's own early stopping | An error in rehone |

## Risks / Trade-offs

- **The result may be "just retrain".** → Then the README says so, and for which data. The user has chosen
  to publish it either way.
- **The shift is made so that a config goes stale.** It shows what rehone does then, not how often that
  happens → The page says so next to the numbers.
- **`keep` depends on one session in month 0** → That is the same for all arms, and 30 seeds vary it.
- **OpenML may be down or change** → The downloads are kept, and the page names the dataset IDs.
- **Bugs in rehone may show up** → Stop, and fix them in a change of their own before the full run.
