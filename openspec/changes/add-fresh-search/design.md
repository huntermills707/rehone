# Design

## Context

See proposal.md for the motivation and the specs for behaviour. `train_steps` from
`add-step-training` does the training. The starting points in the template are
`tuning.py` (463 lines), `trainable.py` (343) and `search.py` (1,375).

Checked with a prototype for this design, on Python 3.14, Ray 2.61, Optuna 5.1, MLflow
3.19, 12 cores, 4 trials at a time:

| Finding | Consequence |
|---|---|
| Reporting at every step: 32 s for 4 trials. Reporting only at pruning steps: 3.2 s for 12 | Report only at pruning steps (D2) |
| New process per trial: 7.2 s for 12 trials. Reused: 3.2 s | Reuse processes (D3) |
| In 12 trials with pruning, only 1 trained to full length, and a pruned trial had the highest score seen | Completed trials only for the best (D4) |
| A report with `step=None`, as a random forest gives, crashes Ray's pruning scheduler | Leave the step out of such a report (D2) |
| Ray refuses a grace period above the maximum | Prune only when `grace_period <= max_iter` (D2) |
| LightGBM with `n_jobs` unset used 5.3 cores in a trial that had reserved 2 | Set unset `n_jobs` (D6) |
| One child run with 5 scores takes 10 ms on a local SQLite store | Record each trial as it ends (D7) |
| On Ctrl-C, Ray stops the trials and returns as if finished | Check that all trials ended (D7) |
| Ray keeps its own Ctrl-C handler after a normal run, so later interrupts do nothing | Put the caller's handler back (D7) |
| An error raised in a Ray callback is swallowed, and the good trial is marked failed | Keep the error, stop the run, raise it afterwards (D7) |
| `tune.with_parameters` keeps 50 MB of data in memory after every search: 50, 100, 150. So does `ray.put`. Data owned by a helper actor: 0, 0, 0 | A helper actor owns the data (D3) |
| Data reaches a Ray task read-only | Select rows inside the task, which copies them (D5) |
| With `reduction_factor=2.5`, Ray prunes at 62.5 steps, and LightGBM refuses `20.0` trees | Whole numbers only |
| Under `uv run`, Ray restarts every worker through `uv run` in a copy of the project, without ignored files | Trials then wait forever if the env file is ignored. Turn it off (D8) |

## Goals / Non-Goals

**Goals:**

- About 550 lines of new code, without comments, docstrings and blank lines (a throwaway
  build of this design took 524). This is a loose guide. Its purpose is to lean on
  sklearn, Ray, Optuna and MLflow instead of rebuilding what they do. If the code goes
  well past it, stop and look for what they already offer.
- Overhead near one second per trial and slot, against 20 s in the template.
- `CVSearch` and the other modes can reuse the trial runner and the recording.

**Non-Goals:**

- Exact reproducibility with several trials at once: the order in which results
  arrive changes what Optuna proposes.
- Resuming an interrupted search.

## Decisions

### D1. Check on the driver first

`fit` does everything that can fail cheaply before starting Ray: numbers, the split,
the scorer, that every choice can be written as JSON, and one config drawn from the
distributions and set on a clone. It then calls `train_steps` on that clone without
iterating. That call checks the model and
gives its warnings, but trains nothing, so early stopping or a wrong `Resume` name is
reported once instead of by every trial.

Order: checks, Ray, MLflow, print the locations, trials, refit, results.

**Splitters** go through sklearn's `check_cv`, as in the template. Any splitter or list
of index pairs works, and rehone needs no list of known ones. At most two splits are
read, which is enough to refuse a splitter with several. The split is made once, in the
driver, so a random splitter without a seed still gives every trial the same rows.
`best_estimator_` trains on all rows, including any the splitter left out. `groups` is
checked for length, passed to `split`, and goes no further. Inputs go through
sklearn's `indexable`, which makes sparse matrices of any format sliceable. No split,
several splits and an empty side are errors for every kind of `validation`.

sklearn's `TimeSeriesSplit` needs at least two splits, so it can't be used here. For
one time split, use a fraction or a `PredefinedSplit`; with `CVSearch` it will work.

### D2. One trial

```python
model = clone(estimator).set_params(**config)
for c in train_steps(model, X_train, y_train, max_iter=..., checkpoints=steps, ...):
    tune.report({"score": ..., "complete": c.complete, "step": c.step})  # no step if None
```

The pruning steps come from the same rule as `ASHAScheduler`, with
`time_attr="step"` and `max_t=max_iter`, so every report lands on a step where Ray
decides. If pruning is off, or `grace_period > max_iter`, the scheduler is FIFO and
there are no checkpoints. In the second case training still counts as pruning-on,
so `partial_fit` models keep the length that `max_iter` gives them.

A score that is not a number raises inside the trial, which makes it a failed one.

*Alternative:* report every step, as the template does. See the table.

### D3. Processes are reused between trials

`reuse_actors=True`. The template starts a new process per trial so that thread pools
are sized before a library is imported. Here all trials of a search reserve the same
CPUs, and Ray already sets `OMP_NUM_THREADS` to that number, so there is nothing to
resize. Revisit for GPU memory in `add-epoch-training`.

A helper actor without CPUs holds `X` and `y`. It stores them with `ray.put` and hands
out the reference inside a list, so that all trials on a machine share one copy;
returning the data itself would copy it for each trial. The actor is ended in a
`finally`, which frees the memory. This costs one small process per search.

### D4. Outcomes come from the reports

A Ray callback in the driver collects each trial's reports. A trial that errored is
failed. One whose last report says `complete` is completed. Anything else that ended
was pruned. The error's text is read from `trial.error_file`, because
`trial.get_error()` is still empty when the callback runs. Ray may "stop" a trial on its very last report; `complete` makes that a
completed trial, without comparing step counts as the template does.

Optuna is told a pruned trial's last score as if it were final, as Ray does by default.
This makes configs that learn slowly look worse than they are. It is the same bias as
pruning itself, and turning pruning off removes both.

### D5. Refit as a Ray task

The best config is trained on all rows by a remote function with the trial's resources
and pruning steps, through the same helper as a trial, with every row selected.
Selecting rows makes a copy, so a stage may edit its input here as in a trial. The
refit's own `StepTrainingWarning`s are dropped, since D9 has given them.
`best_estimator_` comes back pickled. In the prototype this added about 0.01 s to a 0.18 s fit.

*Alternative:* refit in the driver. The template does, and most of its GPU handling
exists because of it.

### D6. Unset `n_jobs` becomes the reserved CPUs

For every parameter named `n_jobs` whose value is `None`, including nested ones, the
trial sets the reserved CPUs. No library is named: for sklearn models `None` means
one core. Below one reserved CPU the value is 1. The refit does the same and sets `None` back afterwards,
so `best_estimator_` isn't tied to the size of a trial. Models that a fitted
meta-estimator holds inside, such as those of `BaggingClassifier`, keep the value.

### D7. Recording

Uses `MlflowClient` only, never `mlflow.start_run` or `set_tracking_uri`, so the
caller's MLflow state isn't touched. The callback from D4 writes each child run when its
trial ends, in one `log_batch`.

Configs are also stored in `trials.json`, because MLflow keeps params as strings. The
file carries a format number, so `add-warm-and-greedy` can reject what it can't read.
Tuples become lists there, and dict keys become strings. A reader must compare choices in their JSON form.
The search space is stored with Optuna's own JSON functions.

If a write to MLflow fails during the search, the search fails: an unrecorded session
can't be a parent later. The callback can't raise, so it keeps the first error, and a
Tune stopper ends the run. `fit` raises the error once Ray returns. Errors while marking
the session failed or killed are ignored, so they can't hide the first one. With a dead
server, MLflow's own retries can delay this by minutes.

Ray pickles its callbacks into the storage path, which may be a shared bucket. The
callback therefore pickles as an empty one (`__reduce__`), so that an MLflow password
isn't written there.

The callback also replaces Ray's Ctrl-C handler with one that remembers the interrupt
and has the same stopper end the run, because Ray doesn't report it. The run is then
marked killed and `KeyboardInterrupt` is raised. Fewer ended trials than `n_trials`
count as an interrupt too. A second Ctrl-C cuts Ray's own cleanup short. Its run then still
holds the trials' CPUs, in a reference cycle, and the next search would wait forever:
rehone collects the garbage at once. The caller's
handler is saved before the trials and put back in a `finally`, so Ctrl-C also works
during the refit, which is then cancelled with `force=True`. Outside the main thread
there is nothing to put back: Python allows no handlers there, and Ray sets none.

### D8. Locations

Resolved once in `_locations.py`, each with its source, then passed on explicitly.
The experiment is the config's name, else `MLFLOW_EXPERIMENT_ID`, else
`MLFLOW_EXPERIMENT_NAME`, else MLflow's `Default`. The ID comes first because
`mlflow.set_experiment` writes it there, and MLflow itself prefers that experiment. It
is ignored when the config names another server; a login doesn't make it another one. A new experiment is created with the
config's `artifact_location`, made absolute if it is a local path. An address is printed and recorded without user name,
password or query string. If two searches create the same experiment at once, the
loser reads the winner's.

Ray: a config's address must match an existing connection, be the address rehone made
that connection with, or be `"auto"`, which in Ray means the cluster that exists. Without a
connection, the search calls `ray.init` and leaves Ray running, so a second search
starts faster.

Before importing Ray to start it or connect to it, rehone sets
`RAY_ENABLE_UV_RUN_RUNTIME_ENV=0`, unless the user has set it. Ray reads it on import,
so users who import Ray first must set it themselves; `docs/api.md` says so.

Code reaches a remote cluster through Ray's own `runtime_env`, set by the user in
`ray.init` or `ray job submit`. The search uses the existing connection, so rehone needs
no code or parameter for it. In a check, a wheel passed as `py_modules` was importable in
Tune trials, and not without it.

### D9. Warnings from trials

Trials run in other processes, so their warnings would be lost in log files. Each
trial catches `StepTrainingWarning` and sends the texts with its first report. The
driver gives each text once, ignoring numbers, so "configured for 1200 steps" and
"configured for 1500 steps" count as the same warning, and skips those already given
by the check in D1.

### D10. Layout

```
src/rehone/search.py       HoldoutSearch
src/rehone/_trials.py      the trial, the scheduler and searcher, the refit
src/rehone/_locations.py   MLflowConfig, RayConfig, resolving and printing
src/rehone/_recording.py   the session's run, child runs, trials.json
```

`import rehone` should not import Ray or MLflow until `fit`, so that `Resume` and
`check_steps` stay quick to use.

### Left out of the reference implementation

| Template | Why it is left out |
|---|---|
| Custom Optuna sampler that counts proposals | It ordered enqueued seeds before random trials. There are no seeds yet; Optuna's own count is enough |
| Best step and refit at the best step | Pruning never shortens a model |
| `predict`, `score` and `classes_` on the search | Use `best_estimator_` |
| `refit=False`, `error_score`, `return_train_score` | No known need; each adds branches to `fit` |
| Storage backends and URI checks | MLflow and Ray report bad locations themselves |
| Recording threads, devices and node per trial | Debugging aids for problems this design avoids |
| Data digest, and structured descriptions of scorers and splitters | Text is enough to see that two sessions differ |
| Checks on each resource value | Ray checks values. We only check that some machine is large enough, because Ray would wait forever |
| Driver-side GPU handling | The refit is a Ray task |

## Risks / Trade-offs

- **The last rows are a poor validation set if data is sorted by class** → Choosing
  a sound split is the user's job. The docs state that a fraction takes the last rows
  and never shuffles.
- **`partial_fit` models train 1000 passes by default** → Document lowering `max_iter`
  for them.
- **Few trials complete.** With reduction factor 3, about two thirds stop at each
  pruning step. In a small search the winner may be the best of two or three →
  Document it; `cv_results_` shows the outcomes.
- **Heavy dependencies with their own release pace** → Set lower bounds to versions the
  tests run, no upper bounds, and test the lowest versions too.
- **Reused processes can leak memory or state between trials** → Test that a trial gives
  the same score in a reused process as alone.
- **The refit model has no score of its own**, because it has seen the validation rows →
  Documented. `add-challenger` compares on test data.
