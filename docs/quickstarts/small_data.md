# Small data

On small data, the score of a single split depends a lot on which rows are in it. `CVSearch` scores every
config by cross-validation instead, here for a random forest.

```sh
pip install rehone
```

```{literalinclude} ../../examples/small_data.py
```

## What to notice

- **The folds differ** by much more than good configs do. That is why one split isn't enough here.
- **The mean is the best of many,** so it tends to be too optimistic. Go by the score on the rows held back.
- **Nothing is stopped early.** Each config trains once per fold, so slow models take long.

## With your own data

- **Rows sorted by time:** hold back the last rows, and use `cv=TimeSeriesSplit(5)`.
- **Several rows per customer or machine:** use `cv=GroupKFold(5)` and pass `groups` to `fit`. Keep the groups
  together in the rows you hold back, too.

[Folds](../api.md#folds) lists more choices. `CVSearch` has the same three modes as `HoldoutSearch`, so you can
retrain as in [Monthly retraining](monthly_retraining.md).
