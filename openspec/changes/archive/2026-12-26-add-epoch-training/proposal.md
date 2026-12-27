# Proposal

## Why

A neural net trains epoch by epoch, which is what pruning needs, but rehone gives a skorch net one
plain `fit` and never stops it early. skorch's `partial_fit` trains `max_epochs` epochs per call, so
the general way for models with `partial_fit` would overtrain it. GPUs, which mostly matter for such
models, have never been tried with rehone.

## What Changes

- skorch nets are recognised without importing skorch, and train epoch by epoch, so they can be
  pruned. In chunks they give the same model as one `fit`, also with learning-rate schedules.
- A net that holds back some rows for its own validation, as skorch does by default, trains as
  configured, with one warning.
- A net that couldn't be sent back from Ray after the search, tried with one config, is an error
  before the first trial.
- The final fit runs in a temporary folder, so files that a model writes there don't replace the user's.
- `MLPClassifier` trains in steps with several output columns too.
- Tests that need a GPU, which run by hand on a machine that has one, and are skipped elsewhere.

### Decisions made for this change

| Question | Decision |
|---|---|
| How do nets train epoch by epoch? | **Built in and detected** (user), like LightGBM and XGBoost. `steps` still wins |
| skorch holds back 20% of the rows by default | **Train as configured, and warn once** (user): `train_split=None` uses all rows |
| Where do the tests run? | **Each test on one machine** (user): the whole suite on a normal computer and on one with GPUs. Clusters of several machines are Ray's job: rehone hands Ray a job, and connects to MLflow and storage |
| A net with skorch's `EarlyStopping` | An error where rehone trains it epoch by epoch, as for the other libraries. `CVSearch` keeps it, as its `fit` is the net's own |
| Does rehone put a net on the GPU? | No. Set `device="cuda"` on the net and reserve a GPU, as decided for all models |
| Several output columns | The [backlog](../../../docs/backlog.md) says to try it when detection changes, and keep it if small. `MLPClassifier` takes a line or two, so it is in. `MultiOutputClassifier` breaks sklearn's scorers after `partial_fit`, so it is out |
| `train_steps`, which `docs/api.md` says to reconsider now | It stays internal. Nobody has asked for it |

### Out of scope

- A Ray cluster of several machines. Added to the backlog, to consider before the first release.
- `MultiOutputClassifier` in steps, and a check before the search for nets inside such wrappers.
- Keras, and other wrappers around neural nets. `steps` takes an adapter for them.
- Choosing a device, checking that a GPU was reserved for a model that uses one, or limiting GPU
  memory.
- Training one model on several GPUs.
- Seeding a net. skorch has no `random_state`; the docs say how.

## Capabilities

### New Capabilities

- `neural-nets`: how both searches train skorch nets.

### Modified Capabilities

- `step-training`: nets are no longer among the models that get a plain `fit`, and neither is
  `MLPClassifier` with several output columns. A net inside another model does get one, where
  `OneVsRestClassifier` and `MultiOutputRegressor` overtrain it today.
- `holdout-search`: what reserving a GPU means, and which mistakes are found before Ray starts.

## Impact

- **Code:** a new module `_skorch.py`, and small changes to `_steps.py`, `_trials.py` and
  `search.py`.
- **Public API:** no new name or parameter.
- **Behaviour:** a skorch net in a `HoldoutSearch` can now be pruned, `max_iter` caps its epochs, and
  its own `EarlyStopping` is an error. Before, it got its own `fit`.
- **Dependencies:** none for users. The tests get a group `nets` with skorch and a CPU build of torch.
