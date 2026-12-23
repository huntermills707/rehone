# Proposal

## Why

Pruning needs a score partway through training, from a model any sklearn scorer
accepts. The template paid for that with about 130 lines of classes imitating
fitted models. This change replaces them with real fitted models at each
checkpoint. It comes first because everything later is built on it: if this
stays small, so can the rest.

## What Changes

- A package skeleton, `rehone`, for Python 3.11 and later. It depends only on
  scikit-learn and NumPy for now.
- An internal training loop, `train_steps(...)`, trains any sklearn estimator or pipeline to its full
  length, and hands the caller a real fitted estimator at each checkpoint. The
  caller chooses the checkpoints and may stop at any of them.
- Automatic detection of `partial_fit` models, LightGBM and XGBoost, without
  importing either library.
- `Resume(length=..., argument=...)`: one line that teaches rehone how another
  library continues training.
- One meaning for `max_iter`: the most steps a model may train, in its own unit.
- A model that can't train in steps gets one plain `fit` and one warning.
- A clear error when a model trained in steps has its own early stopping on.
- `check_steps(...)`: users can compare chunked training with uninterrupted
  training for their own adapter.

### Decisions made for this change

| Question | Decision |
|---|---|
| A model's own early stopping | Error before training, if the model is trained through an adapter |
| `partial_fit` with pruning off | The model's own `fit`. **This narrows rule 2 of the brief:** for these models the pruning switch does change the length |
| `max_iter` when a plain `fit` is used | Doesn't apply: the model trains as configured, and its length is reported as unknown |
| Where LightGBM's warning lives | In a small built-in LightGBM adapter |
| Python versions | 3.11 and later |
| `train_steps` | Internal for now. Reconsider after `add-epoch-training` |
| Pipelines | Any sklearn `Pipeline` or subclass, including imbalanced-learn's |

### Out of scope

- Searching, choosing checkpoints, pruning decisions and scoring.
- Ray, Optuna and MLflow, including as dependencies.
- skorch and other epoch-based training, and GPU placement.
- `warm_start`, caching of pipeline stages, and training a middle pipeline stage
  in steps.
- Extra `fit` arguments such as `sample_weight` or `eval_set`.
- Automatic CatBoost support. It gets a plain `fit` unless the user passes
  `steps=`.
- Hosted CI and publishing to PyPI.

## Capabilities

### New Capabilities

- `step-training`: training an estimator to its full length, in steps where it
  can, with a usable fitted model at each checkpoint, and checking that an
  adapter does this correctly.

### Modified Capabilities

None.

## Impact

- **Code:** all new. Nothing exists yet.
- **Public API:** `Resume`, `check_steps` and `StepTrainingWarning`. `docs/api.md`
  has the target for the whole package.
- **Dependencies:** `scikit-learn` and `numpy`. LightGBM, XGBoost and
  imbalanced-learn are used by tests only.
- **Docs:** the brief and design notes need updating to match the decisions
  above.
- **Later changes:** `add-fresh-search` calls `train_steps` in each trial and
  for the refit. `add-epoch-training` adds an adapter for skorch.
