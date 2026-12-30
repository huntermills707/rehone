# Backlog

Possible improvements, not planned work. Each needs a reason to spend the lines:
staying small is a requirement.

## Prune `partial_fit` classifiers with `class_weight="balanced"`

- **Today:** a plain `fit` and a warning, so no pruning. Affects `SGDClassifier`
  and `Perceptron`. LightGBM, XGBoost and samplers in a pipeline are unaffected.
- **Why:** sklearn's `partial_fit` refuses `"balanced"`. It is meant for data
  arriving in batches, so it can't know the class frequencies.
- **Workaround:** pass the weights as a dict, computed with sklearn's
  `compute_class_weight`. That is pruned, and gave the same `SGDClassifier` as
  `"balanced"` in a check with plain `fit`.
- **Idea:** we always hold all training rows, so the `partial_fit` adapter could
  compute the weights itself. Afterwards it must put `"balanced"` back, or a refit
  on new data would reuse old weights. About 5 lines (a guess).
- **Do it when:** someone searches such models on data large enough for pruning
  to matter.

## Prune other `partial_fit` classifiers with several output columns

- **Today:** `MLPClassifier` trains in steps, since `add-epoch-training`. The others get
  a plain `fit` and a warning. Ordinary multiclass, one column with three or more
  classes, trains in steps. So do regressors with several columns, and XGBoost.
- **Why:** sklearn's classifiers disagree on what `classes` should be:

| Model | `classes` it needs | In steps? |
|---|---|---|
| `MultiOutputClassifier` | A list with the labels of each column | Yes, but sklearn's scorers then fail |
| `MLPClassifier`, 0/1 columns | The column indices, `np.arange(n_columns)` | Built |
| `OneVsRestClassifier`, 0/1 columns | None works: its `partial_fit` refuses them | No |

- **Why not `MultiOutputClassifier`:** it sets `classes_` only in `fit`, so after
  `partial_fit` sklearn's own scorers fail: `accuracy`, `f1_macro` and `roc_auc` did. It
  would also need rules for the settings of its inner model.
- **Do it when:** sklearn sets `classes_` in its `partial_fit`, and someone needs it.

## Test a Ray cluster of several machines

- **Today:** every test runs on one machine, some against a separate cluster there. Clusters
  are Ray's job: rehone hands Ray a job, and connects to MLflow and storage.
- **Idea:** run a search on a cluster of two machines, with the storage on S3 and a net whose
  module is in a wheel.
- **Do it when:** someone uses rehone on such a cluster. Decided for 0.1.0: not tested, and `README.md` says so.

## Compare rehone versions on a remote cluster

- **Today:** documented only. A cluster with another rehone version than the user's
  script can fail with a confusing error, or behave slightly differently.
- **Idea:** compare the two versions when a search starts, and raise an error that names
  both.
- **Do it when:** someone runs into it.

## Weights for parents

- **Today:** every parent counts the same, however old or small its session is. The order
  of `parents` settles equal ranks, and leaving one out excludes it.
- **Idea:** a weight per parent, in the spirit of sklearn's `sample_weight`, that divides
  the rank in the one sort key of `_seeds.choose`. The default of 1 keeps today's order. A
  discount for age would be one way to fill it, never a hidden constant.
- **Do it when:** old or poor sessions keep taking places from better configs.

## `param_defaults`

- **Today:** a parameter that an earlier config lacks takes the estimator's own value. If
  that is unset or outside the space, no earlier config can be reused, and the error says
  to set it. Common with XGBoost, where most are unset.
- **Idea:** values declared on the search, used before the estimator's own. Only the dict
  passed to `_seeds.choose` would change.
- **Do it when:** setting the value on the estimator turns out to be a nuisance.

## Prune between folds

- **Today:** every trial of `CVSearch` trains all its folds, however poor the first ones are.
- **Idea:** report the mean so far after each fold, with the number of folds as the step, and
  let the scheduler that `HoldoutSearch` uses stop poor trials. A pruned trial would have no
  mean, so it can't be reused, as today.
- **Watch out:** folds differ in difficulty. Trials are only comparable after the same number
  of folds, and with few folds there is little to save.
- **Do it when:** someone cross-validates models slow enough for it to matter.

## Folds in parallel

- **Today:** the folds of a trial run one after another, and `max_concurrent_trials` trials at
  once. That uses the machine well, except at the end of a search, or when there are fewer
  trials than room for them, as in `greedy`.
- **Idea:** train each fold as a Ray task with a trial's resources. The API stays the same.
- **Do it when:** few configs with slow models and many folds, such as leave-one-group-out,
  leave a cluster idle.

## Smooth out what the quick starts showed

Writing the scripts in `examples/` showed these awkward parts. The scripts work around or explain
all but the first:

- **Ray's output buries the result.** A script prints 270 to 600 lines, and rehone has no setting for
  that. Idea: a parameter that is passed on to the `verbose` of Ray's `RunConfig`.
- **The best trial is hard to look up.** `rank_test_score.argmin()` picks a failed trial if there is
  one, as its rank is NaN. Idea: `best_index_`, as in sklearn.
- **`cv_results_["steps"]` holds decimals,** as unknown steps are NaN. So epochs print as `30.0`.
- **A default first search leaves little to reuse,** as most trials are pruned. You have to set
  `enable_pruning=False` one month ahead, or name several parents.
- **`find_sessions()` lists the searches for every model** in the experiment, unless each has a
  `data_label`. Idea: show it earlier in the documentation, or filter by type of model.
- **A `warm` search with fewer than 10 trials tries only random new configs,** as `n_startup_trials`
  is 10 and also counts the reused ones.
- **A neural net needs several settings at once:** its module in a file of its own, float32 data,
  `train_split=None`, a lower `grace_period` and an older torch.

**Do it when:** another change to `src/` needs a new run of the benchmark anyway, or users trip over
one of them.
