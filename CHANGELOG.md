# Changelog

The API may change before version 1.0. Such changes are listed here.

## 0.1.0 (not released yet)

The first release: repeated hyperparameter search for models that are retrained as their data changes.

- **Two searches with an sklearn-style interface:** `HoldoutSearch` scores configs on one validation split,
  `CVSearch` by cross-validation.
- **Three modes:** `fresh` searches anew, `warm` starts from the best configs of earlier sessions, and `greedy`
  retrains only those. `find_sessions` lists the sessions to start from, by label or type of model.
- **`challenger`,** a method of both searches, compares the new model with the one it would replace.
- **Training in steps,** so that `HoldoutSearch` can stop poor configs early: LightGBM, XGBoost, PyTorch nets through
  skorch, and most sklearn models with `partial_fit`. `Resume` adds another library, and `check_steps` tries it out. All
  warnings about it are a `StepTrainingWarning`.
- **Quiet by default.** `verbose=1` shows Ray's progress. `best_index_` finds the best trial in `cv_results_`.
- **Runs on your machine by default.** `RayConfig` and `MLflowConfig` point it to a Ray cluster, storage and an
  MLflow server.
- **Four quick starts** in `examples/`, and a [site](https://huntermills707.github.io/rehone/) with them and the API.
