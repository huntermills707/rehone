# When is searching again worth it?

Models are retrained every month as their data changes. This compares searching again, in rehone's
modes, with training the first month's config again.

**Status:** the scripts and the questions are fixed, the results are not in yet.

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
