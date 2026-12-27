"""Months of retraining, with and without searching again. See README.md for the questions.

    python benchmarks/run.py OUT --jobs 8          everything, 30 seeds
    python benchmarks/run.py OUT --quick           one seed and 5 months, to try it
    python benchmarks/run.py OUT --seeds 1 --jobs 1    for the seconds, in a folder of its own

One process per dataset, model and seed. A job that has finished isn't run again, so an
interrupted run goes on when it is started again. Every month has these arms:

    default    the model's own defaults, no search
    keep       the best config of month 0, trained again
    fresh      a new search
    warm       up to 3 configs from its own last three sessions, then a search
    greedy     up to 3 configs from its own last three sessions, nothing else
    reference  a new search with 100 trials
    checked    `warm` or `keep`, whichever is better on the earlier half of the test rows
"""

import argparse
import fcntl
import hashlib
import json
import math
import os
import shutil
import subprocess
import sys
import tempfile
import time
import warnings
from importlib.metadata import version
from itertools import product
from pathlib import Path

os.environ["OMP_NUM_THREADS"] = "1"  # a job uses one CPU at a time

import numpy as np

import data
import nets

TRIALS, REFERENCE_TRIALS, REUSED = 30, 100, 3
HOURS = 6  # a job that takes longer hangs
PACKAGES = ("rehone", "ray", "optuna", "mlflow", "scikit-learn", "lightgbm", "torch",
            "skorch", "numpy")


def job(out, name, model, seed, n_months):
    """All arms of one dataset, model and seed. Returns a row per month and arm."""
    from sklearn.metrics import get_scorer

    from rehone import HoldoutSearch, MLflowConfig, RayConfig, StepTrainingWarning

    warnings.simplefilter("ignore", StepTrainingWarning)
    classify, length = data.classifies(name), nets.LENGTH[model]
    scoring = "neg_log_loss" if classify else "neg_root_mean_squared_error"
    scorer = get_scorer(scoring)
    rows, history = [], {}

    for month, parts in enumerate(data.months(name, seed, out / "data")[:n_months]):
        if model == "net":
            parts = data.for_nets(parts, classify)
        (X_train, y_train), (X_val, y_val), (X_test, y_test) = parts
        X, y = np.concatenate([X_train, X_val]), np.concatenate([y_train, y_val])
        split = [(np.arange(len(X_train)), np.arange(len(X_train), len(X)))]
        half = len(X_test) // 2  # the rows are in the order of time
        earlier, later = (X_test[:half], y_test[:half]), (X_test[half:], y_test[half:])
        estimator = nets.make(model, classify, X.shape[1], seed)

        def updates(config, n_rows):
            """What one step costs: one tree, or an epoch's gradient updates."""
            return 1 if model == "lightgbm" else math.ceil(n_rows / config["batch_size"])

        def record(arm, fitted, cost, started, **more):
            rows.append({"month": month, "arm": arm, "cost": int(cost),
                         "seconds": time.perf_counter() - started,
                         "loss": -float(scorer(fitted, X_test, y_test)),
                         "loss_later": -float(scorer(fitted, *later)), **more})

        def plain(arm, config):
            started = time.perf_counter()
            fitted = nets.make(model, classify, X.shape[1], seed).set_params(**config)
            fitted.fit(X, y)
            steps = config.get("n_estimators", length)
            record(arm, fitted, steps * updates(config, len(X)), started, params=config)
            return fitted

        def search(arm, mode="fresh", n_trials=TRIALS):
            started = time.perf_counter()
            parents = history.get(arm, [])[-3:][::-1] if mode != "fresh" else []
            found = HoldoutSearch(
                estimator, nets.SPACES[model], n_trials=n_trials, scoring=scoring,
                validation=split, random_state=1000 * seed + month,
                grace_period=3 if model == "net" else 10, max_concurrent_trials=1,
                mode=mode, parents=parents, n_seeds=REUSED,
                mlflow_config=MLflowConfig(f"sqlite:///{out}/mlflow.db", "benchmark",
                                           f"{out}/artifacts"),
                ray_config=RayConfig(storage_path=f"{out}/ray")).fit(X, y)
            trials = found.cv_results_
            cost = sum(steps * updates(config, len(X_train))
                       for steps, config in zip(np.nan_to_num(trials["steps"]),
                                                trials["params"]))
            cost += length * updates(found.best_params_, len(X))  # the final fit
            history.setdefault(arm, []).append(found.run_id_)
            record(arm, found.best_estimator_, cost, started, params=found.best_params_,
                   run=found.run_id_, parents=parents,
                   steps=[None if np.isnan(s) else int(s) for s in trials["steps"]],
                   outcomes=trials["outcome"].tolist())
            return found

        plain("default", nets.DEFAULTS[model])
        if month == 0:
            first = search("start")
            history = {"warm": [first.run_id_], "greedy": [first.run_id_]}
            continue
        kept = plain("keep", first.best_params_)
        search("fresh")
        warm = search("warm", "warm")
        search("greedy", "greedy")
        search("reference", n_trials=REFERENCE_TRIALS)

        started = time.perf_counter()
        result = warm.challenger(*earlier, incumbent=kept)
        cost = sum(r["cost"] for r in rows
                   if r["month"] == month and r["arm"] in ("warm", "keep"))
        started -= sum(r["seconds"] for r in rows
                       if r["month"] == month and r["arm"] in ("warm", "keep"))
        record("checked", result.estimator if result.is_better else kept, cost, started,
               used="warm" if result.is_better else "keep",
               relative_gain=-result.gain / result.incumbent_score)
    return rows


def code():
    """A hash of the benchmark's code and rehone's: their results must not be mixed."""
    import rehone

    here, package = Path(__file__).parent, Path(rehone.__file__).parent
    files = [here / "data.py", here / "nets.py", here / "run.py",
             *sorted(package.glob("*.py"))]
    return hashlib.sha256(b"".join(f.read_bytes() for f in files)).hexdigest()[:12]


def run_job(out, kind, name, model, seed, n_months):
    import rehone  # before Ray, which it prepares
    import ray

    started_with = code()
    work = Path(tempfile.mkdtemp(prefix="bench-"))  # short, as Ray needs it to be
    (work / "data").symlink_to((out / "data").resolve())
    try:
        # A small Ray of its own for each job, as several run at once
        ray.init(num_cpus=2, include_dashboard=False, object_store_memory=2**28,
                 _temp_dir=str(work / "tmp"), log_to_driver=False)
        rows = job(work, name, model, seed, n_months)
        ray.shutdown()
    finally:
        shutil.rmtree(work, ignore_errors=True)
    file = result_file(out, kind, name, model, seed)
    file.with_suffix(".tmp").write_text(json.dumps({
        "dataset": name, "model": model, "seed": seed, "code": started_with,
        "python": sys.version.split()[0],
        "versions": {p: version(p) for p in PACKAGES}, "rows": rows}))
    file.with_suffix(".tmp").rename(file)  # only a finished job has one


def result_file(out, kind, name, model, seed):
    return out / kind / f"{name}-{model}-{seed}.json"


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("out", type=Path, help="folder for the data and the results")
    parser.add_argument("--jobs", type=int, default=4, help="how many at once")
    parser.add_argument("--seeds", type=int, default=30)
    parser.add_argument("--quick", action="store_true")
    parser.add_argument("--datasets", nargs="+", default=data.DATASETS)
    parser.add_argument("--models", nargs="+", default=list(nets.SPACES))
    parser.add_argument("--job", nargs=3, help=argparse.SUPPRESS)  # started by this script
    args = parser.parse_args()
    out = args.out.resolve()
    kind, seeds, n_months = ("quick", 1, 5) if args.quick else (
        "full", args.seeds, data.MONTHS)
    if args.job:
        name, model, seed = args.job
        return run_job(out, kind, name, model, int(seed), n_months)

    (out / kind).mkdir(parents=True, exist_ok=True)
    # The jobs hold the lock too, so that none runs twice if only this process was killed
    lock = (out / "lock").open("w")
    try:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        sys.exit(f"Jobs of an earlier start are still running in {out}")
    old = [f.name for f in (out / kind).glob("*.json")
           if json.loads(f.read_text())["code"] != code()]
    if old:
        sys.exit(f"{len(old)} results in {out / kind} come from other code, such as "
                 f"{old[0]}. Use another folder, or delete them")
    for name in args.datasets:
        data.months(name, 0, out / "data")  # downloads it once, before the jobs
    todo = [(name, model, str(seed)) for seed, name, model
            in product(range(seeds), args.datasets, args.models)
            if not result_file(out, kind, name, model, seed).exists()]
    print(f"{len(todo)} jobs to run", flush=True)
    running, failed = {}, []
    while todo or running:
        if todo and len(running) < args.jobs:
            work = todo.pop(0)
            with result_file(out, kind, *work).with_suffix(".log").open("w") as log:
                process = subprocess.Popen(
                    [sys.executable, __file__, str(out), "--job", *work,
                     *["--quick"] * args.quick], stdout=log, stderr=log,
                    pass_fds=[lock.fileno()])
            running[process] = work, time.time()
        time.sleep(1)
        for process, (work, started) in running.items():
            if time.time() - started > HOURS * 3600:
                process.terminate()
        for process in [p for p in running if p.poll() is not None]:
            work, started = running.pop(process)
            failed += [work] * (process.returncode != 0)
            print(f"{time.strftime('%F %T')} {'-'.join(work)}: "
                  f"{'FAILED' if process.returncode else 'done'} after "
                  f"{time.time() - started:.0f} s, {len(todo)} waiting", flush=True)
    sys.exit(f"Failed: {failed}" if failed else 0)


if __name__ == "__main__":
    main()
