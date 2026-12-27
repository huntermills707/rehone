"""The pilot, with random configs and without rehone.

    python benchmarks/pilot.py shift OUT    does the first month's config go stale?
    python benchmarks/pilot.py spread OUT   how much do results vary between seeds?

Its seeds are not used in the full run. The best of 30 configs on the validation rows is
trained again on training and validation rows, and its loss measured on the test rows.
"""

import argparse
import os
import warnings
from concurrent.futures import ProcessPoolExecutor
from itertools import product

os.environ["OMP_NUM_THREADS"] = "1"  # one CPU per process

import numpy as np
import optuna
from sklearn.metrics import log_loss, root_mean_squared_error

import data
import nets

SEEDS = range(1000, 1010)
CONFIGS = 30


def random_configs(model, seed):
    optuna.logging.set_verbosity(optuna.logging.ERROR)
    study = optuna.create_study(sampler=optuna.samplers.RandomSampler(seed=seed))
    return [study.ask(nets.SPACES[model]).params for _ in range(CONFIGS)]


def loss(model, name, parts, config, seed, train, test):
    """Train a config on some parts of a month, and measure its loss on another."""
    classify = data.classifies(name)
    X, y = (np.concatenate(side) for side in zip(*(parts[i] for i in train)))
    fitted = nets.make(model, classify, X.shape[1], seed).set_params(**config).fit(X, y)
    X, y = parts[test]
    if classify:
        return log_loss(y, fitted.predict_proba(X))
    predicted = fitted.predict(X)
    return root_mean_squared_error(y, predicted) if np.isfinite(predicted).all() else np.inf


def best(model, name, parts, configs, seed):
    return min(configs, key=lambda c: loss(model, name, parts, c, seed, [0], 1))


def month(name, model, seed, number, folder):
    parts = data.months(name, seed, folder)[number]
    return data.for_nets(parts, data.classifies(name)) if model == "net" else parts


def stale(job):
    """The loss of the first month's config in the last month, against a new one's."""
    warnings.simplefilter("ignore")
    model, name, seed, folder = job
    first, last = (month(name, model, seed, n, folder) for n in (0, data.MONTHS - 1))
    old = best(model, name, first, random_configs(model, seed), seed)
    new = best(model, name, last, random_configs(model, seed + 500), seed)
    old, new, default = (loss(model, name, last, c, seed, [0, 1], 2)
                         for c in (old, new, nets.DEFAULTS[model]))
    return old / new - 1, old / default - 1


def shift(folder, pool, models):
    for model, name in product(models, ("steady", "shifting")):
        result = 100 * np.array(list(pool.map(
            stale, [(model, name, seed, folder) for seed in SEEDS])))
        mean, error = result.mean(axis=0), result.std(axis=0, ddof=1) / len(SEEDS) ** 0.5
        print(f"{model:9} {name:9} first month's config against a new one "
              f"{mean[0]:+.1f}% (standard error {error[0]:.1f}), against the defaults "
              f"{mean[1]:+.1f}% ({error[1]:.1f}); worse than new in "
              f"{(result[:, 0] > 0).sum()} of {len(SEEDS)}", flush=True)


def two_searches(job):
    """In four months, the loss of one new config against another one, and of the first
    month's config against a new one."""
    warnings.simplefilter("ignore")
    model, name, seed, folder = job
    one, other = (random_configs(model, s) for s in (seed, seed + 500))
    first = best(model, name, month(name, model, seed, 0, folder), one, seed)
    result = []
    for number in (2, 4, 6, 8):
        parts = month(name, model, seed, number, folder)
        a, b, kept = (loss(model, name, parts, c, seed, [0, 1], 2) for c in (
            best(model, name, parts, one, seed), best(model, name, parts, other, seed),
            first))
        result.append((a / b - 1, kept / b - 1))
    return result


def spread(folder, pool, models):
    """Four months instead of eight make the spread a little too large."""
    for model in models:
        jobs = [(model, name, seed, folder) for name in data.DATASETS for seed in SEEDS[:5]]
        result = 100 * np.array(list(pool.map(two_searches, jobs))).reshape(
            len(data.DATASETS), 5, 4, 2)
        new, kept = np.moveaxis(result.mean(axis=2).std(axis=1, ddof=1), 1, 0)
        moved = data.DATASETS.index("shifting")
        others = np.delete(kept, moved)
        stale = result[moved, :, 2:, 1].mean(axis=1)
        print(f"{model}: standard deviation between seeds, in %: "
              + ", ".join(f"{n} {s:.1f}" for n, s in zip(data.DATASETS, new)))
        for what, deviation in (
                ("two new searches, all datasets", (new ** 2).sum() ** 0.5 / len(new)),
                ("first config against a new one, other datasets",
                 (others ** 2).sum() ** 0.5 / len(others)),
                ("first config against a new one, end of shifting", stale.std(ddof=1))):
            print(f"  {what}: 95% interval with 30 seeds about "
                  f"+-{2.05 * deviation / 30 ** 0.5:.2f}%", flush=True)
        print(f"  first config against a new one, end of shifting: {stale.mean():+.1f}%")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("what", choices=("shift", "spread"))
    parser.add_argument("out")
    parser.add_argument("--models", nargs="+", default=list(nets.SPACES))
    parser.add_argument("--jobs", type=int, default=10)
    args = parser.parse_args()
    for name in data.OPENML:
        data.months(name, 0, f"{args.out}/data")  # downloads it once, before the jobs
    with ProcessPoolExecutor(args.jobs) as pool:
        globals()[args.what](f"{args.out}/data", pool, args.models)
