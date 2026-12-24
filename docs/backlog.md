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

## Prune `partial_fit` classifiers with several output columns

- **Today:** a plain `fit` and a warning. Ordinary multiclass, one column with
  three or more classes, already trains in steps. So do regressors with several
  columns, and XGBoost.
- **Why:** sklearn's classifiers disagree on what `classes` should be:

| Model | `classes` it needs | In steps? |
|---|---|---|
| `MultiOutputClassifier` | A list with the labels of each column | Works |
| `MLPClassifier`, 0/1 columns | The column indices, `np.arange(n_columns)` | Works |
| `OneVsRestClassifier`, 0/1 columns | None works: its `partial_fit` refuses them | No |

- **Idea:** support the first two, which behave well, and keep the plain `fit` for
  the rest. **Agreed:** try this when a later change touches the `partial_fit`
  adapter or detection. Keep it only if it stays a few lines.

## Compare rehone versions on a remote cluster

- **Today:** documented only. A cluster with another rehone version than the user's
  script can fail with a confusing error, or behave slightly differently.
- **Idea:** compare the two versions when a search starts, and raise an error that names
  both.
- **Do it when:** someone runs into it.
