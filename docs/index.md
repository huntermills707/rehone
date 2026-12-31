# rehone

rehone searches hyperparameters for small and medium models that you retrain as new data comes in.
Instead of starting from nothing every time, a search can start from the best configs of earlier ones:

- **`fresh`:** a new search
- **`warm`:** retrain the best earlier configs on today's data, then search on
- **`greedy`:** retrain only the best earlier configs

Afterwards, `challenger` compares the new model with the one it would replace. The interface follows
scikit-learn. Ray Tune runs the trials, Optuna picks the configs and MLflow records them, all on your
machine unless you say otherwise.

## When to use it

```{include} ../README.md
:start-after: "## When to use it"
:end-before: "## What to expect"
```

## Install

```sh
pip install rehone
```

rehone needs Python 3.11 to 3.14, as Ray doesn't support 3.15 yet, and is tested on Linux. You also need
the library of your model, such as LightGBM. The API may still change before version 1.0.

## Quick starts

Each is a complete script with made-up data, and runs in about 20 seconds on a laptop. Copy it, run it, then
put in your own data.

| Quick start | Shows |
|---|---|
| [Monthly retraining](quickstarts/monthly_retraining.md) | All three modes with LightGBM, and whether the new model is better. **Start here** |
| [Small data](quickstarts/small_data.md) | Cross-validation with a random forest |
| [A neural net](quickstarts/neural_net.md) | A PyTorch net, with poor configs stopped early |
| [Your own library](quickstarts/your_own_library.md) | Stopping poor configs early with a library that rehone doesn't know |

## Read on

- [Which mode?](which-mode.md) helps you choose between `fresh`, `warm` and `greedy`.
- [Public API](api.md) describes every class and parameter.
- [The benchmark](benchmark.md) measures when searching again is worth it.
- [The repository](https://github.com/huntermills707/rehone) has the source, the changelog and the place to
  report issues.

```{toctree}
:hidden:
:caption: Quick starts

quickstarts/monthly_retraining
quickstarts/small_data
quickstarts/neural_net
quickstarts/your_own_library
```

```{toctree}
:hidden:
:caption: Guide

which-mode
api
Benchmark <benchmark>
```
