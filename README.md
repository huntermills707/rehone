# rehone

Repeated hyperparameter search for models that are retrained as their data
changes. Each session can start from what earlier sessions learned:

- `fresh`: a new search
- `warm`: re-evaluate the best earlier configs on today's data, then search on
- `greedy`: retrain only the best earlier configs

An sklearn-style interface over Ray Tune, Optuna and MLflow.

**Status: early.** Training in steps works; searching does not exist yet. The plan
is in [docs/openspec-brief.md](docs/openspec-brief.md), the reasoning in
[docs/design-notes.md](docs/design-notes.md) and the target API in
[docs/api.md](docs/api.md).

## Training in steps

To stop a poor model early, rehone trains it in chunks and scores it in between.
Models with `partial_fit`, LightGBM and XGBoost are recognised automatically.
Anything else gets one plain `fit` and is never stopped early.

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

**LightGBM with random draws** (row or column sampling, `extra_trees`, GOSS, DART
or quantized gradients) gives a different model when trained in chunks, because
LightGBM restarts its draws each time it continues. The same seed and checkpoints
still give the same model. rehone warns about this with `StepTrainingWarning`.
Without random draws, and for XGBoost, chunks match one `fit`.
