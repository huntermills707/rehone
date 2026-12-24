# rehone

Repeated hyperparameter search for models that are retrained as their data
changes. Each session can start from what earlier sessions learned:

- `fresh`: a new search
- `warm`: re-evaluate the best earlier configs on today's data, then search on
- `greedy`: retrain only the best earlier configs

An sklearn-style interface over Ray Tune, Optuna and MLflow.

**Status: early.** `fresh` searches work, with `HoldoutSearch`; `warm` and `greedy`
do not exist yet. The plan is in [docs/openspec-brief.md](docs/openspec-brief.md), the reasoning in
[docs/design-notes.md](docs/design-notes.md) and the target API in
[docs/api.md](docs/api.md).

## Searching

```python
from lightgbm import LGBMClassifier
from optuna.distributions import FloatDistribution, IntDistribution
from rehone import HoldoutSearch

space = {"learning_rate": FloatDistribution(0.01, 0.3, log=True),
         "num_leaves": IntDistribution(8, 128)}

search = HoldoutSearch(LGBMClassifier(n_estimators=300), space, n_trials=30)
search.fit(X, y)
search.best_estimator_.predict(X_new)
```

Poor configs are stopped early, and the best one is trained again on all rows. Each
search prints where it runs and records itself in MLflow; by default, all of that is
on your machine.

**Choosing validation rows.** By default, configs are scored on the last 20% of the
rows, in the order given, without shuffling: right for rows sorted by time, wrong for
rows sorted by class. `validation` also takes another fraction or any sklearn splitter
with one split, such as `ShuffleSplit(n_splits=1)` or, for groups,
`GroupShuffleSplit(n_splits=1)`. See
[Validation and groups](docs/api.md#validation-and-groups).

## Training in steps

To stop a poor model early, rehone trains it in chunks and scores it in between.
Models with `partial_fit`, LightGBM and XGBoost are recognised automatically.
Anything else gets one plain `fit` and is never stopped early, with a warning.

**Not stopped early yet**, although the model has `partial_fit`:

- `SGDClassifier` and `Perceptron` with `class_weight="balanced"`, which sklearn's
  `partial_fit` refuses. Pass the weights as a dict instead; sklearn's
  `compute_class_weight` gives them. LightGBM is not affected.
- Classifiers with several output columns. Ordinary multiclass works.
- skorch models.

See the [backlog](docs/backlog.md) for what could change.

**Another library** takes one line, if its `fit` can continue from an earlier
model. Name the parameter for how many steps to train, and the `fit` argument
that takes the earlier model:

```python
from rehone import Resume

steps = Resume(length="rounds", argument="previous")
```

**Try it** with `check_steps`, which trains in chunks and in one go, and compares
the predictions:

```python
from rehone import check_steps

print(check_steps(OtherBooster(), X, y, steps=steps))
```

A library that needs more than this, such as CatBoost, takes a small adapter
object: see [docs/api.md](docs/api.md#training-in-steps).

**LightGBM with random draws** (row or column sampling, `extra_trees`, GOSS, DART
or quantized gradients) gives a different model when trained in chunks, because
LightGBM restarts its draws each time it continues. The same seed and checkpoints
still give the same model. rehone warns about this with `StepTrainingWarning`.
Without random draws, and for XGBoost, chunks match one `fit`. The exception is
anything that depends on the round number, such as a learning-rate callback,
which starts again in each chunk.
