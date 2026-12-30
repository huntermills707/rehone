# Your own library

rehone stops poor configs early by training in chunks and scoring in between. It recognises LightGBM, XGBoost,
skorch nets and most scikit-learn models with `partial_fit`. For another library, `Resume` says how to continue
from an earlier model. Here, a small class stands in for that library.

```sh
pip install rehone
```

```{literalinclude} ../../examples/your_own_library.py
```

## What to notice

- **`check_steps` comes first.** It trains once in chunks and once in one go. `predictions_match` and
  `steps_match` should both be true. If not, a stopped config wasn't judged on the model you would get.
- **Some libraries differ for a good reason:** set a `random_state` first if yours draws at random. If it samples rows,
  it may differ even then, and the `assert` is too strict.
- **Many configs were stopped** after 10 or 30 of the 60 rounds.

## With your own library

- **What it needs:** a parameter for how long to train, and an argument of `fit` that takes the earlier model.
  Name both in `Resume`.
- **`count`** should count what was trained, such as trees, not read the parameter back.
  Without it, `steps_match` is `None`.
- **If that isn't enough,** as for CatBoost, write a small adapter: see
  [Training in steps](../api.md#training-in-steps).
- **Without `steps`,** any model with the interface of scikit-learn still works. It gets one plain `fit` and is
  never stopped early, with a warning.
