# Design

## Context

See proposal.md for the motivation and the specs for behaviour. `_steps.detect` picks an adapter, an
object with `full_length(model)` and `fit_to(model, previous, done, step, X, y)`. `train_steps` calls
it once per checkpoint.

Checked with prototypes, on skorch 1.4.0:

| Finding | Consequence |
|---|---|
| Three chunks through `partial_fit` match one `fit`, except with `ReduceLROnPlateau` (predicted probabilities up to 0.042 apart). `partial_fit` tells the callbacks that training begins, and that schedule then forgets its history | Don't use `partial_fit` (D1) |
| Three chunks through `fit_loop(X, y, epochs=n)`, with one `on_train_begin` before them, match with every schedule tried: step, cosine, one-cycle and plateau. Also with a module that is already an instance, and with `warm_start` | Use that (D1) |
| Without `on_train_end` after the last chunk, a net that goes back to its best epoch (`Checkpoint(load_best=True)`) is another model: 0.87 apart. With it, the same | Tell the callbacks at full length (D1) |
| `fit_loop` asks `train_split` for its rows every time. An unseeded `ValidSplit(0.2)` gives others in every chunk, so a net later trains on rows it was validated on (0.079 apart). skorch's default split isn't random | Documented: give such a split a whole number as `random_state` |
| A callback may read `max_epochs`, such as a schedule that ends with it. If that is set to the epochs trained so far, the net differs from one `fit` (0.30 apart) | Put the net's own value back during a chunk (D1) |
| A net inside `OneVsRestClassifier` or `MultiOutputRegressor` has its `max_epochs` under the name `estimator__max_epochs`, so rehone uses the wrapper's `partial_fit`: `max_epochs` epochs per pass | Look at the last part of every name (D4) |
| Scoring between chunks uses up torch's random numbers, so with shuffling or dropout the model differs from one `fit` (0.03 to 0.05 apart). Without scoring in between, it matches | Not a fault: other random draws. Documented |
| A callback stops a net by raising `KeyboardInterrupt`, as `EarlyStopping` does. `partial_fit` catches it, and `fit_loop` doesn't | Refuse `EarlyStopping`, and turn the interrupt into an error that says so (D2) |
| `get_params` of an unfitted net shows its callbacks only as the list that was passed. `callbacks__<name>=None` turns one off, and leaves it in the list | Look in that list, and skip those turned off (D2) |
| skorch pickles a net's weights with plain `pickle`, which finds classes by name. In a Ray process, `__main__` is Ray's own script, so a module class defined in the user's script or notebook isn't there: a search failed in the final fit, after all trials, with `Can't pickle <class '__main__.M'>`. A round trip within one process doesn't show this | Try it in a Ray process before the first trial (D3) |
| With torch 2.16.0 (December 2026), no fitted net of skorch 1.4.0 can be unpickled, with or without rehone. `torch_load_kwargs={"weights_only": False}` helps. torch 2.15, 2.12 and 2.9 work | The same check finds it (D3). The tests use torch below 2.16 |
| Under Ray, torch uses as many threads as the trial has CPUs | Nothing to do |
| `MLPClassifier.partial_fit` takes the column numbers as `classes`, and sklearn's scorers work after it | D4 |
| A subclass may have a `fit` of its own, which `fit_loop` skips: one that casts `X` failed, and one that scales it would train on the wrong data without an error. skorch's own `ExactGPRegressor` has one too | Only nets with skorch's standard `fit` train in steps (D1) |
| Two nets with the same absolute `dirname` in `Checkpoint` load each other's weights | Documented: leave out `dirname`, as Ray gives every trial a folder of its own |
| The final fit is a plain Ray task, not a trial. It runs in the folder the search was started from, so `Checkpoint` replaced a `params.pt` there | Give it a temporary folder (D3) |

On a machine with two GPUs, with a Ray cluster of its own and a calling process that sees no GPU:

| Finding | Consequence |
|---|---|
| Trials that reserve a GPU see only that one | Nothing to build |
| `best_estimator_` comes back on the CPU and predicts. skorch and XGBoost say so in warnings of their own | Nothing to build |
| The final fit runs on a GPU, and so does another one started later from the same search, as `challenger` does | Nothing to build |
| With `device="cuda"` but no GPU reserved, a trial sees all GPUs and uses the first, so all trials share it | Documented: rehone doesn't know a library's device parameter |

## Goals / Non-Goals

**Goals:**

- About 70 new lines, without comments, docstrings and blank lines (a guess and a loose guide).
- A net trained in chunks is the net that its own `fit` gives, apart from random draws.

**Non-Goals:**

- Supporting every callback. One that reads `max_epochs` sees the net's own, also when `max_iter` is
  lower, and one that stops the net fails the trial.

## Decisions

### D1. An adapter for skorch

`Epochs`, in `_skorch.py`, next to `_lightgbm.py`. It imports nothing from skorch.

- A net is a model with a `fit_loop` method and a `max_epochs` parameter. `detect` chooses `Epochs` for
  it, before it looks at `partial_fit`, if its `fit`, `partial_fit` and `fit_loop` are skorch's standard ones: their
  `__module__` is `skorch.net`, `skorch.classifier` or `skorch.regressor`. A net with others keeps its
  plain `fit`, with the usual warning that it can't be pruned. D2's warning and D3 apply to it too.
- `full_length` is `max_epochs`.
- `fit_to` initializes a clone on the first call and notifies `on_train_begin`. Every call runs
  `fit_loop` for the missing epochs with the net's own `max_epochs`, and then sets that to the number
  trained so far, so that a clone of the result trains as long, as for the other libraries.
- The last call must notify `on_train_end`, but an adapter isn't told which one is the last.
  `_train_in_steps` calls `adapter.finish(model, fitted, X, y)` after the last chunk, if the adapter has such
  a method. Only `Epochs` does, and it isn't documented for users' own adapters.

With pruning off, a net trains through the adapter too, in one chunk, so `max_iter` caps it either
way. That is the rule for models whose training can continue, and `partial_fit` is the exception.

*Alternative:* an adapter in the docs for users to copy, as for CatBoost. Rejected by the user:
nets would silently not be pruned.

*Alternative:* use `partial_fit` and refuse `ReduceLROnPlateau`, as the reference does. It is more code
and does less.

### D2. What is said about a net before training

- **`EarlyStopping`** in the list of callbacks, as a callback, a named pair or a class: an error, by
  class name through the inheritance chain. One that `callbacks__<name>=None` turns off is skipped.
  `refuse_early_stopping` asks the adapter for it.
- **Another callback that stops the net,** or an `EarlyStopping` that a subclass adds, isn't seen before
  training. `fit_to` turns its `KeyboardInterrupt` into a `RuntimeError`, which says that a callback
  or Ctrl-C stopped the net, and that pruning and `max_iter` control its length. The trial fails with that.
- **`train_split`** that is skorch's `ValidSplit`, by class name: a `StepTrainingWarning` that the net
  holds rows back, and that `train_split=None` uses all. Other values are the user's own:
  `predefined_split`, for one, holds nothing back. `_check_model` gives it, for both searches. No config
  differs in this, as a split can't be written as JSON and so can't be searched over.

### D3. Sending a net between processes

For a net, `fit` runs one more Ray task before it looks up or creates the MLflow experiment: it
initializes the net with the config that `_check_model` tries, and returns it pickled as the final fit
does. The calling process unpickles it. If pickling or unpickling fails, an error gives the cause and
says what helps: classes in a file that can be imported, and the parameter for torch 2.16.

If the net can't be initialized with that config, the task returns nothing and the search goes on: the
lowest values of a space may not fit together, and trials report such errors one by one. One config is
enough, since what fails depends on the classes and versions. A space that searches over
`torch_load_kwargs` can still fail in the final fit, and so can a net inside a
wrapper such as `OneVsRestClassifier`: only a net itself or the last stage of a pipeline is tried.
With an adapter in `steps` the task is skipped, as the adapter may return another kind of model.

`Task` gets a clone of the estimator. A net the user has already fitted would otherwise carry its
weights to the workers, and fail there with an unexplained error before this check.

`refit` already starts such a task. What the two share, the resources and the unpickling, becomes one
function that takes what to run. The task uses the resources of a trial, as a net on `cuda` can't be
initialized without a GPU. It takes 1 to 2 seconds (a guess), for nets only.

That function also runs both tasks in a temporary folder, and goes back afterwards, as Ray reuses its
processes. Files that a model writes to a relative path then don't end up in the user's folder, or in
that of another search. This applies to all models: in trials, relative paths already lead to the
trial's folder. The files are deleted with the folder. A model that reads them again later needs an
absolute path, and `Checkpoint` needs `load_best=True` to have an effect on `best_estimator_`.

*Alternative:* check in every trial. That gives the error as "all trials failed", after a session has
been recorded, and it misses what only the calling process can't load.

*Alternative:* put the classes into the worker's `__main__` module, so that notebooks work. That
reaches into Ray's process, and covers only classes that are found by name in the parameters.

*Alternative:* do this for every model. Others are pickled by Ray's `cloudpickle`, which takes classes
from a script.

### D4. Several output columns, and nets inside other models

`PartialFit` works out `classes`: the labels for one column, as now, and `np.arange(n_columns)` for an
`MLPClassifier` with several. Other classifiers with several columns keep their plain `fit`.

`MultiOutputClassifier`, which the backlog names too, is left out. It sets `classes_` only in `fit`, so
after `partial_fit` sklearn's own scorers fail (`accuracy`, `f1_macro` and `roc_auc` did), and it needs
rules for the settings of its inner model.

`detect` compares the last part of a parameter's name with `max_epochs`, not the whole name. A net
inside `MultiOutputRegressor` or `OneVsRestClassifier` then gets a plain `fit`. Today it is overtrained:
`max_epochs` epochs for every pass.

### D5. Tests

- `tests/test_nets.py` needs skorch and is skipped without it. Its module classes are in
  `tests/toy_nets.py`, as they must be importable.
- `tests/test_gpu.py` is skipped where torch sees no GPU, and its test with two GPUs where there is one.
  It uses the fixture for a separate Ray cluster, and a process that sees no GPU as the caller.
- The group `nets` holds `skorch` and `torch<2.16`, from PyTorch's index of CPU builds. Apart from
  `integrations`, since it takes about 1 GB. The machine with GPUs gets a CUDA build instead.
- Where to run the GPU tests is not in the repository.

### Left out of the reference implementation

| Template | Why it is left out |
|---|---|
| A subclass of the net for users to copy | The adapter works on the net itself |
| An error for `ReduceLROnPlateau` | It works here |
| Placing models on the reserved GPU, and back on the CPU | Decided earlier: a model places itself. skorch and XGBoost fall back to the CPU by themselves |
| Setting `CUDA_VISIBLE_DEVICES` per trial | Ray does it for trials that reserve a GPU |
| Refusing GPU settings without a reservation, and recording where a model trained | It needs a list of every library's parameters |
| Rules for fractions of a GPU | Ray has its own |
| Its own patience per epoch | Pruning compares trials instead |
| Keras | No request for it |

## Risks / Trade-offs

- **A net of 10 epochs, skorch's default, is never pruned,** as `grace_period` is 10 too → The docs say
  to set it for nets, with an example.
- **An unseeded net** starts from other weights in every trial and in the final fit, so the same config
  scores differently → Documented: call `torch.manual_seed` in the module's `__init__`.
- **`check_steps` on an unseeded net** reports that the predictions don't match → The same sentence.
- **Another module class with the same parameter names counts as the same type of model,** since the
  estimator is a `NeuralNetClassifier` either way. Parents then give no warning, and `challenger` trains
  their config → Documented: name parents of the same network only, or subclass the net.
- **`fit_loop` and `notify` could change in skorch.** Both are public and documented there → The tests
  compare chunks with one `fit`.
- **A search over nets that used `EarlyStopping` now fails** → The error says to turn it off or use
  `CVSearch`. rehone has no release yet.
- **A misspelled net parameter with `__` is only found in the trials,** and leaves a failed session →
  Documented. Finding it earlier needs a private method of skorch or a list of its prefixes, which
  would be hard to maintain (decided by the user).
- **The tests with a GPU run by hand** → The tasks name them, and the brief says to run them before a
  release.
