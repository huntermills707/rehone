# Monthly retraining

A LightGBM model is searched once, then retrained on the data of each new month: first with `warm`,
then with `greedy`. At the end, `challenger` tells whether the new config beats the earlier one.

```sh
pip install rehone lightgbm
```

```{literalinclude} ../../examples/monthly_retraining.py
```

## What to notice

- **A search prints little while it runs.** To follow a long one, set `verbose=1`, which shows Ray's progress, or
  look at the session in MLflow, where each trial appears when it ends.
- **Month 3 trained only three configs,** the best of the two earlier sessions, and none is new.
- **"The earlier config" is a normal outcome.** `challenger` only prefers the new config if it gains more than
  `min_gain`. If the best config is still the same one, the gain is 0.
- **Both models are ready to use.** The earlier config was trained again on the data of month 3 too.

## Where things are stored

By default, everything stays on your machine:

| What | Where |
|---|---|
| Sessions, which later searches start from | `mlflow.db` and `mlruns/`, in the folder where you run the script |
| Ray's files about the trials | `~/ray_results` |
| Ray's session files | `/tmp/ray`. Ray leaves them there, so delete old ones if they pile up |

So run next month's script in the same folder, or `find_sessions` won't find the earlier searches. To look at
the sessions in a browser, run `mlflow ui --backend-store-uri sqlite:///mlflow.db` there. Every search
prints where it stores things, and [the API page](../api.md#where-things-run-and-are-stored) shows how to
change that.

## With your own data

In practice, each month is a script of its own.

- **Replace `load_month`** with your data, sorted by time, and use more trials.
- **Think one month ahead:** only trials that completed can be reused, and by default most are stopped early. Set
  `enable_pruning=False` on searches to start from later, as in month 1, or name several parents.
- **Several models in one place:** `find_sessions(estimator=model)` tells different types apart. For the same type,
  such as one model per product, give every search a `data_label` and pass it to `find_sessions` too.
- **Choose a mode:** [Which mode?](../which-mode.md) helps you decide between `warm` and `greedy`.
- **Note which session's config you deployed:** `greedy.run_id_` if the new one won, else
  `result.parent_run_id`. List it first in `parents` next month, as `challenger` compares with the best config
  of the first parent. `find_sessions` gives the newest first, which may have lost its comparison. See
  [Comparing with an incumbent](../api.md#comparing-with-an-incumbent).
