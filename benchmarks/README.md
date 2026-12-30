# When is searching again worth it?

Models are retrained every month as their data changes. This compares searching again, in rehone's
modes, with training the first month's config again.

## Answers

300 jobs: 5 datasets, 2 models, 30 seeds, 9 months each. No job failed, and none of the 390,720 trials.

| Question | LightGBM | Net |
|---|---|---|
| 1. `warm` better than `keep`, last three months of `shifting` | **Yes:** -6.40% [-7.51, -5.29] | **Yes:** -8.65% [-9.84, -7.47] |
| 1. The same, over the other datasets | **Undecided:** -0.52% [-1.42, +0.37] | **No:** +1.55% [+0.35, +2.75] |
| 2. `warm` less than 1% above `fresh`, at a lower cost | **Yes:** +0.02% [-0.59, +0.63], 76% of the cost | **Yes:** -0.43% [-0.99, +0.13], 91% of the cost |
| 2. `greedy` less than 1% above `fresh`, at a lower cost | **Undecided:** +1.05% [-0.08, +2.18], 41% of the cost | **Undecided:** +0.82% [-0.08, +1.71], 34% of the cost |
| 3. `checked` less than 1% above the better of `warm` and `keep` | **Yes:** -1.22% [-1.52, -0.92] | **Yes:** -2.71% [-3.33, -2.10] |

What that means:

- **Where the data shifts, searching again pays.** The first month's config falls further behind almost every
  month, to about 8% (LightGBM) and 10% (net) above a new search.
- **Where it doesn't clearly shift, training the same config again is hard to beat,** at about a tenth of the cost.
- **`warm` is as good as `fresh`, and saves little:** 9 to 24% of the training, 8 to 13% of the seconds.
- **`greedy` is quick, but doesn't look for anything new.** It takes about 40% of the seconds of `fresh`, and is
  4 to 5% worse on `shifting`.
- **Comparing the new model with the old one pays.** `checked` beat both always searching and always keeping.
  It costs as much as `warm` and `keep` together.

**Noticed only afterwards,** so not evidence of the same weight:

- On `electricity`, the net's first config beat a new search by 5.4%, mostly in two of the eight months.
- LightGBM's defaults beat every search on `bike` and `beijing`, by 1 to 3%. The defaults have 100 trees, all others 300.
- `checked` also had a lower loss than `fresh`: -1.2% [-1.9, -0.4] for LightGBM, -3.0% [-3.7, -2.4] for the net.
- 100 trials were no better than 30 on average.

## What this can't say

- **How often data shifts like `shifting`.** That shift was made, and chosen in the pilot, so that a config goes stale.
- **How other data behaves.** On the real datasets a seed changes only the search, so the intervals cover its
  luck and not the choice of data. Three real datasets are few.
- **How much time large models save.** These train in seconds or less, so Ray and MLflow take part of the time.
- **When to search again.** No arm measures drift, and neither does rehone.

## The questions, fixed before the full run

1. **Main question:** is `warm` better than `keep` in the last three months of `shifting`, and over all
   months of the other datasets? Yes, if the whole interval is below 0.
2. **Minimum promise:** is the loss of `warm` and `greedy` less than 1% above that of `fresh`, at a lower
   cost?
3. **`checked`:** is its loss less than 1% above that of `warm` or `keep`, whichever has the lower average?

Losses are compared as ratios, averaged over the months of a seed. Questions 2 and 3 are answered for each
model over all five datasets, with equal weight. With 95% t intervals over 30 seeds, the answer is **yes** if
the whole interval is below 1%, **no** if it is all above, and otherwise **undecided**, which is not a yes.

| Arm | Every month |
|---|---|
| `default` | The model's own defaults, no search. For the net, one ordinary config (`nets.py`) |
| `keep` | The best config of month 0, trained again |
| `fresh` | A new search, 30 trials |
| `warm` | 30 trials, starting with up to 3 configs from its own last three sessions |
| `greedy` | Up to 3 configs from its own last three sessions, nothing else |
| `reference` | A new search with 100 trials |
| `checked` | `challenger` picks `warm` or `keep` on the earlier half of the test rows, and is scored on the later half |

## Results

### LightGBM

Difference in loss, in %, with 95% intervals. Below 0, the first arm is better. `checked` is compared on the
later half of the test rows.

| Loss, % | `steady` | `shifting` | `bike` | `electricity` | `beijing` | All |
|---|---|---|---|---|---|---|
| `warm` against `keep` | -1.3 [-2.4, -0.3] | -3.5 [-4.4, -2.6] | +0.1 [-0.9, +1.2] | -0.9 [-4.3, +2.6] | -0.0 [-1.2, +1.2] | -1.1 [-1.9, -0.4] |
| `keep` against `fresh` | +0.4 [-1.5, +2.2] | +5.2 [+4.0, +6.4] | +0.9 [-0.3, +2.2] | +0.9 [-3.7, +5.5] | +1.1 [-0.4, +2.6] | +1.7 [+0.5, +2.9] |
| `warm` against `fresh` | -1.1 [-2.5, +0.4] | +1.4 [+1.0, +1.8] | +0.9 [-0.1, +1.8] | -1.7 [-3.6, +0.3] | +0.7 [-0.1, +1.4] | +0.0 [-0.6, +0.6] |
| `greedy` against `fresh` | +0.3 [-1.5, +2.2] | +4.2 [+3.0, +5.3] | -0.4 [-1.3, +0.5] | -0.1 [-4.4, +4.3] | +1.2 [+0.0, +2.5] | +1.1 [-0.1, +2.2] |
| `greedy` against `keep` | -0.0 [-0.5, +0.5] | -0.9 [-1.5, -0.3] | -1.2 [-2.1, -0.4] | -0.6 [-1.8, +0.5] | +0.3 [-0.7, +1.2] | -0.5 [-0.8, -0.2] |
| `reference` against `fresh` | -0.5 [-0.9, -0.2] | +0.0 [-0.1, +0.1] | +0.5 [-0.0, +1.1] | -0.5 [-1.6, +0.6] | -0.2 [-0.7, +0.3] | -0.1 [-0.4, +0.1] |
| `reference` against `keep` | -0.4 [-2.3, +1.5] | -4.8 [-5.8, -3.7] | -0.1 [-1.2, +1.1] | +1.8 [-2.5, +6.1] | -0.7 [-2.1, +0.8] | -0.8 [-1.9, +0.3] |
| `checked` against `warm` | -0.6 [-0.9, -0.3] | -0.2 [-0.3, -0.1] | -1.2 [-1.8, -0.6] | -2.8 [-4.0, -1.7] | -1.2 [-1.9, -0.6] | -1.2 [-1.5, -0.9] |
| `checked` against `keep` | -2.0 [-2.8, -1.2] | -3.8 [-4.6, -2.9] | -0.9 [-1.6, -0.1] | -3.1 [-6.0, -0.2] | -1.6 [-2.5, -0.7] | -2.3 [-2.9, -1.7] |

Loss, divided by that of the defaults:

| Loss / defaults' loss | `steady` | `shifting` | `bike` | `electricity` | `beijing` |
|---|---|---|---|---|---|
| `keep` | 0.903 | 1.036 | 1.035 | 0.833 | 1.022 |
| `fresh` | 0.902 | 0.985 | 1.028 | 0.835 | 1.014 |
| `warm` | 0.890 | 0.998 | 1.034 | 0.812 | 1.019 |
| `greedy` | 0.903 | 1.026 | 1.021 | 0.826 | 1.022 |
| `reference` | 0.897 | 0.985 | 1.032 | 0.828 | 1.012 |

Cost per month, in trees, and seconds from a run of one seed with nothing next to it (lowest to highest dataset):

| Arm | `steady` | `shifting` | `bike` | `electricity` | `beijing` | Against `fresh` | Seconds a month | Seconds, against `fresh` |
|---|---|---|---|---|---|---|---|---|
| `default` | 100 | 100 | 100 | 100 | 100 | 4% | 0.1 to 0.2 | 1% |
| `keep` | 300 | 300 | 300 | 300 | 300 | 11% | 0.2 to 0.4 | 2% |
| `fresh` | 3,386 | 2,481 | 3,166 | 2,236 | 2,551 | 100% | 15.9 to 18.3 | 100% |
| `warm` | 1,835 | 1,794 | 2,196 | 1,943 | 2,425 | 76% | 14.9 to 17.2 | 92% |
| `greedy` | 1,180 | 1,180 | 1,180 | 1,030 | 940 | 41% | 5.6 to 7.1 | 36% |
| `reference` | 9,763 | 6,886 | 9,024 | 5,939 | 7,145 | 279% | 42.4 to 53.1 | 270% |
| `checked` | 2,135 | 2,094 | 2,496 | 2,243 | 2,725 | 87% | 15.5 to 17.5 | 95% |

`keep` against `fresh`, month by month: when does the first config go stale?

| Month | `steady` | `shifting` | `bike` | `electricity` | `beijing` | All |
|---|---|---|---|---|---|---|
| 1 | +1.5 [-0.8, +3.9] | +1.9 [+0.5, +3.3] | +4.0 [+2.2, +5.8] | +1.9 [+0.1, +3.8] | +0.8 [-2.6, +4.2] | +2.0 [+0.7, +3.4] |
| 2 | -1.2 [-3.9, +1.4] | +2.1 [+0.9, +3.4] | +2.8 [+0.2, +5.4] | -6.5 [-16.3, +3.2] | +2.7 [+1.3, +4.0] | -0.0 [-2.3, +2.2] |
| 3 | -0.2 [-3.1, +2.7] | +3.9 [+2.5, +5.2] | +1.9 [-0.4, +4.1] | +5.1 [-6.2, +16.4] | -2.8 [-5.0, -0.6] | +1.6 [-0.9, +4.0] |
| 4 | +0.2 [-2.0, +2.4] | +4.8 [+3.5, +6.1] | -3.1 [-5.5, -0.6] | +3.7 [-4.8, +12.3] | -0.5 [-3.0, +2.0] | +1.0 [-0.8, +2.9] |
| 5 | -1.2 [-3.6, +1.3] | +6.3 [+5.1, +7.5] | +0.1 [-3.6, +3.9] | -2.0 [-8.8, +4.8] | +2.2 [-0.1, +4.4] | +1.1 [-0.9, +3.1] |
| 6 | +1.4 [-1.2, +4.0] | +7.2 [+5.8, +8.5] | +1.4 [-0.3, +3.1] | +1.2 [-2.0, +4.4] | -1.8 [-3.6, +0.1] | +1.9 [+0.8, +3.0] |
| 7 | +0.6 [-2.1, +3.3] | +7.7 [+6.1, +9.2] | -0.6 [-2.2, +1.0] | +3.1 [-0.2, +6.4] | +9.6 [+4.4, +14.8] | +4.1 [+2.6, +5.5] |
| 8 | +1.8 [-1.2, +4.8] | +7.6 [+6.2, +8.9] | +1.1 [-1.6, +3.8] | +0.8 [-3.8, +5.3] | -1.2 [-3.6, +1.1] | +2.0 [+0.8, +3.2] |

### Net

Difference in loss, in %, with 95% intervals. Below 0, the first arm is better. `checked` is compared on the
later half of the test rows.

| Loss, % | `steady` | `shifting` | `bike` | `electricity` | `beijing` | All |
|---|---|---|---|---|---|---|
| `warm` against `keep` | -0.0 [-1.0, +0.9] | -5.9 [-6.9, -4.9] | -1.5 [-5.0, +2.0] | +8.5 [+6.4, +10.5] | -0.8 [-1.7, +0.2] | +0.1 [-0.9, +1.0] |
| `keep` against `fresh` | -0.5 [-1.7, +0.6] | +6.8 [+5.7, +8.0] | +0.6 [-3.8, +5.0] | -5.4 [-6.9, -3.8] | +2.0 [+1.0, +3.0] | +0.7 [-0.2, +1.7] |
| `warm` against `fresh` | -0.6 [-1.6, +0.3] | +0.4 [+0.1, +0.6] | -2.8 [-4.4, -1.2] | +0.3 [-1.1, +1.8] | +0.6 [-0.6, +1.8] | -0.4 [-1.0, +0.1] |
| `greedy` against `fresh` | -0.2 [-1.3, +0.8] | +4.8 [+4.1, +5.5] | +2.3 [-1.7, +6.4] | -4.4 [-6.1, -2.6] | +1.6 [+0.3, +2.8] | +0.8 [-0.1, +1.7] |
| `greedy` against `keep` | +0.3 [-0.3, +1.0] | -1.9 [-2.8, -0.9] | +2.3 [+0.7, +4.0] | +1.6 [+0.4, +2.9] | -0.2 [-1.2, +0.8] | +0.5 [-0.0, +0.9] |
| `reference` against `fresh` | -0.5 [-1.1, +0.1] | -0.0 [-0.2, +0.2] | -3.0 [-4.5, -1.4] | +1.7 [+0.4, +3.0] | +0.7 [-0.1, +1.4] | -0.2 [-0.6, +0.2] |
| `reference` against `keep` | +0.2 [-0.8, +1.3] | -6.2 [-7.3, -5.2] | -1.1 [-5.0, +2.7] | +10.9 [+8.7, +13.1] | -0.4 [-1.2, +0.4] | +0.7 [-0.3, +1.6] |
| `checked` against `warm` | -1.4 [-1.8, -1.0] | -0.1 [-0.2, -0.0] | -2.6 [-3.6, -1.6] | -7.4 [-8.6, -6.2] | -1.2 [-2.1, -0.3] | -2.5 [-2.9, -2.2] |
| `checked` against `keep` | -1.6 [-2.2, -0.9] | -6.0 [-7.0, -5.0] | -4.2 [-6.7, -1.7] | +0.1 [-1.0, +1.2] | -1.9 [-2.7, -1.1] | -2.7 [-3.3, -2.1] |

Loss, divided by that of the defaults:

| Loss / defaults' loss | `steady` | `shifting` | `bike` | `electricity` | `beijing` |
|---|---|---|---|---|---|
| `keep` | 0.860 | 1.029 | 0.768 | 0.898 | 0.985 |
| `fresh` | 0.866 | 0.963 | 0.777 | 0.971 | 0.973 |
| `warm` | 0.859 | 0.966 | 0.747 | 0.963 | 0.974 |
| `greedy` | 0.863 | 1.009 | 0.782 | 0.909 | 0.980 |
| `reference` | 0.861 | 0.962 | 0.748 | 0.983 | 0.978 |

Cost per month, in gradient updates, and seconds from a run of one seed with nothing next to it (lowest to highest dataset):

| Arm | `steady` | `shifting` | `bike` | `electricity` | `beijing` | Against `fresh` | Seconds a month | Seconds, against `fresh` |
|---|---|---|---|---|---|---|---|---|
| `default` | 720 | 720 | 1,208 | 1,200 | 1,136 | 10% | 1.4 to 2.4 | 4% |
| `keep` | 801 | 801 | 1,220 | 1,147 | 1,246 | 10% | 1.4 to 3.0 | 5% |
| `fresh` | 9,821 | 7,053 | 16,135 | 10,314 | 10,424 | 100% | 36.9 to 61.7 | 100% |
| `warm` | 7,826 | 6,441 | 13,472 | 10,805 | 10,223 | 91% | 34.0 to 48.0 | 87% |
| `greedy` | 2,833 | 2,849 | 4,328 | 3,799 | 4,047 | 34% | 17.0 to 19.6 | 42% |
| `reference` | 30,784 | 21,196 | 50,862 | 30,707 | 31,462 | 306% | 97.9 to 186.8 | 274% |
| `checked` | 8,627 | 7,242 | 14,692 | 11,952 | 11,468 | 101% | 36.2 to 50.8 | 92% |

`keep` against `fresh`, month by month: when does the first config go stale?

| Month | `steady` | `shifting` | `bike` | `electricity` | `beijing` | All |
|---|---|---|---|---|---|---|
| 1 | +1.2 [-0.8, +3.1] | +1.4 [+0.0, +2.8] | -0.0 [-5.5, +5.5] | +1.0 [-0.3, +2.3] | +2.5 [-1.1, +6.1] | +1.2 [-0.1, +2.5] |
| 2 | -0.6 [-2.5, +1.2] | +3.3 [+1.9, +4.7] | +3.5 [-0.6, +7.7] | -31.5 [-36.6, -26.5] | -7.4 [-10.0, -4.8] | -6.5 [-7.9, -5.2] |
| 3 | -0.3 [-1.9, +1.2] | +4.9 [+3.5, +6.4] | -13.4 [-19.2, -7.6] | +6.9 [-1.4, +15.1] | -0.6 [-3.3, +2.0] | -0.5 [-2.4, +1.4] |
| 4 | -2.0 [-3.6, -0.4] | +7.1 [+5.8, +8.4] | -0.3 [-10.4, +9.9] | +3.8 [+1.2, +6.4] | +14.1 [+10.2, +18.1] | +4.5 [+2.4, +6.7] |
| 5 | -1.9 [-4.3, +0.5] | +8.9 [+7.5, +10.3] | -1.2 [-8.0, +5.7] | -8.0 [-11.0, -5.0] | -2.4 [-5.0, +0.2] | -0.9 [-2.5, +0.7] |
| 6 | +0.1 [-2.1, +2.2] | +9.4 [+8.0, +10.8] | +7.0 [-1.3, +15.4] | -1.8 [-3.4, -0.2] | +1.1 [-0.5, +2.8] | +3.2 [+1.3, +5.1] |
| 7 | -1.3 [-3.6, +1.0] | +9.8 [+8.3, +11.2] | +8.1 [+0.8, +15.4] | -0.7 [-3.3, +1.8] | +7.6 [+2.0, +13.2] | +4.7 [+2.6, +6.8] |
| 8 | +0.9 [-1.6, +3.3] | +10.0 [+8.3, +11.6] | +1.0 [-4.0, +6.0] | -12.7 [-16.3, -9.2] | +1.3 [-1.9, +4.5] | +0.1 [-1.4, +1.5] |

## The pilot: choosing the shift

Only random configs, without rehone, and with other seeds than the full run. The best of 30 configs in
month 0 is compared with the best of 30 others in the last month. The data moves from a fine structure with
little noise to a simple signal with much noise. The aim, for LightGBM: at least 3% on `shifting`, and
nothing noticeable on `steady`. All that was tried:

| Fine structure | Noise, first to last month | Seeds | `shifting` | `steady` |
|---|---|---|---|---|
| `sin(4x)` | 0.1 to 3 | 10 | +6.6% | +3.2% (standard error 5.7) |
| `sin(4x)` | 0.5 to 3 | 5 | +4.5% | +4.3% (5.1) |
| `sin(4x)` | 0.7 to 3 | 5 | +2.6% | +2.1% (2.2) |
| `sin(4x)` | 0.7 to 5 | 5 | +2.5% | as above |
| `sin(4x)` | 1 to 3 | 5 | +2.1% | -1.1% (1.8) |
| `sin(4x)` | 1 to 5 | 5 | +2.1% | as above |
| `sin(2x)` | 0.5 to 3 | 5 | +3.9% | +2.4% (2.2) |
| **`sin(2x)`, chosen** | 0.5 to 3 | 10 | **+3.6%** (0.7), worse in 10 of 10 | +1.8% (2.2), worse in 5 of 10 |

With less noise at the start, a config goes stale by more, but the results on `steady` vary too much
between seeds.

**Nets** run on the same data, with these differences between the first month's config and a new one:

| Fine structure | Noise | Training rows, first to last month | Seeds | `shifting` | `steady` |
|---|---|---|---|---|---|
| `sin(4x)` | 0.1 to 3 | 2400 | 10 | Not finished | +0.2% (0.3) |
| `sin(4x)` | 0.5 to 3 | 2400 | 5 | +0.4% | |
| `sin(4x)` | 0.5 to 3 | 2400 to 600 | 5 | -0.4% | |
| `sin(4x)` | 1 to 3 | 2400 | 5 | +0.3% | |
| `sin(4x)` | 1 to 3 | 2400 to 600 | 5 | -0.3% | |
| **`sin(2x)`, chosen** | 0.5 to 3 | 2400 | 10 | **+8.4%** (1.6), worse in 10 of 10 | -1.0% (1.6), worse in 5 of 10 |

Probably `sin(4x)` is too fine for these nets to learn, so there was little to go stale. That wasn't checked.

A net session of 30 trials took 60 to 101 s on one CPU and 98 to 102 s on an RTX 2060 SUPER, so the nets
train on the CPU.

**Are 30 seeds enough?** From the pilot, with 5 seeds per dataset and 4 months instead of 8, which makes
the spread a little too large:

| 95% interval with 30 seeds, about | LightGBM | Net |
|---|---|---|
| Two new searches, all datasets (questions 2 and 3) | ±0.6% | ±0.8% |
| First config against a new one, end of `shifting` (question 1) | ±1.1%, for a difference of 3.8% | ±1.2%, for 6.5% |
| First config against a new one, other datasets (question 1) | ±0.9% | ±1.1% |

So they can show that two arms are the same within 1%, if the true difference is close to 0. Nets on `bike`
vary the most, with a standard deviation of 9% between seeds. The differences between months in a trial run
of one seed, with real sessions, suggest up to ±0.9% for LightGBM and ±1.0% for the nets. Then an answer
can remain undecided even if there is no difference.

## Settings of its own

- `default` is LightGBM with its own 100 trees. All other LightGBM models have 300.
- For the nets, features are scaled by the training rows and cut off at 5 standard deviations.
- One CPU per job. The nets train on the CPU too.

## Repeating it

From the repository's root, in an environment of its own:

```sh
pip install -e . --group integrations --group nets
python benchmarks/run.py OUT --quick                    # one seed and 5 months, to try it
python benchmarks/analyze.py OUT --quick
python benchmarks/run.py OUT --jobs 8                   # everything
python benchmarks/analyze.py OUT
python benchmarks/run.py SECONDS --seeds 1 --jobs 1     # the seconds, with nothing next to it
python benchmarks/analyze.py SECONDS --seeds 1 --seconds
```

`OUT` and `SECONDS` are folders of your choice. The real datasets are downloaded from OpenML: `bike` 42712,
`electricity` 151, `beijing` 46285. An interrupted run goes on when it is started again.

- **Time:** 18 hours for everything with 8 jobs, and 3 hours 45 minutes for the seconds.
- **Computer:** Intel Xeon E5-1650 v3 (12 threads), 31 GB of memory, Ubuntu 24.04. No GPU was used.
- **Versions:** rehone at commit `666cf96`, Python 3.13.18, Ray 2.61.0, Optuna 5.1.0, MLflow 3.19.0,
  scikit-learn 1.10.0, LightGBM 4.7.0, torch 2.15.0, skorch 1.4.0, NumPy 2.5.5.
- **Since then,** `smooth-first-use` changed what a search prints and how sessions are found, not how models are
  trained or configs are chosen. `analyze.py` still refuses to mix these results with new ones, as the code differs.
