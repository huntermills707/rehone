"""The five datasets: each is 9 months of rows to train on, validate on and test on.

Within a month these follow each other in time. The synthetic months are drawn one by
one, the others are cut from public data that is sorted by time.
"""

from pathlib import Path

import numpy as np
import pandas as pd

MONTHS = 9
DATASETS = ("steady", "shifting", "bike", "electricity", "beijing")
OPENML = {"bike": 42712, "electricity": 151, "beijing": 46285}
ROWS = {"bike": 17379, "electricity": 45312, "beijing": 41757}
SHIFT = 1.0  # how far the source of `shifting` has moved in the last month


def classifies(name):
    return name == "electricity"


def months(name, seed, folder):
    """For every month, three pairs of X and y: training, validation, test."""
    if name in OPENML:  # the seed changes nothing here
        X, y, cuts = globals()[f"_{name}"](_download(name, Path(folder)))
        parts = [[slice(a, b) for a, b in zip(c, c[1:])] for c in cuts]
        return [[(X[p], y[p]) for p in month] for month in parts]
    return synthetic(seed, SHIFT if name == "shifting" else 0.0)


def synthetic(seed, shift, sizes=(2400, 600, 4000)):
    """Moves from fine structure with little noise (0) to a simple, noisy signal (1)."""
    rng = np.random.default_rng([seed, 1])
    result = []
    for month in range(MONTHS):
        moved = shift * month / (MONTHS - 1)
        X = rng.normal(size=(sum(sizes), 15))
        fine = np.sin(2 * X[:, :3]).sum(axis=1) + X[:, 3] * X[:, 4]
        simple = X[:, 5] + 0.5 * X[:, 6]
        noise = rng.normal(size=len(X)) * (0.5 + 2.5 * moved)
        y = (1 - moved) * fine + moved * simple + noise
        ends = np.cumsum(sizes)
        result.append([(X[a:b], y[a:b]) for a, b in zip([0, *ends], ends)])
    return result


def for_nets(parts, classify):
    """Scale the features, and a target that is a number, by the training rows.

    Features are cut off at 5 standard deviations: in some months of `electricity`, a
    column hardly varies in the training rows, and reaches hundreds of them later.
    """
    X, y = parts[0]
    center, scale = X.mean(axis=0), X.std(axis=0)
    scale[scale < 1e-9] = 1  # a constant column
    if classify:
        targets = [y.astype(np.int64) for _, y in parts]
    else:
        targets = [((t - y.mean()) / y.std()).astype(np.float32)[:, None]
                   for _, t in parts]
    return [(((X - center) / scale).clip(-5, 5).astype(np.float32), t)
            for (X, _), t in zip(parts, targets)]


def _download(name, folder):
    file = folder / f"{name}.csv"
    if not file.exists():
        from sklearn.datasets import fetch_openml

        folder.mkdir(parents=True, exist_ok=True)
        frame = fetch_openml(data_id=OPENML[name], as_frame=True, parser="auto",
                             data_home=str(folder)).frame
        frame.to_csv(file.with_suffix(".tmp"), index=False)
        file.with_suffix(".tmp").rename(file)  # so that no file is half written
    frame = pd.read_csv(file)
    if len(frame) != ROWS[name]:
        raise ValueError(f"{file} has {len(frame)} rows instead of {ROWS[name]}")
    return frame


def _numbers(frame):
    """Numbers instead of texts, in the order of the alphabet."""
    texts = frame.select_dtypes(exclude="number").columns
    return frame.assign(**{c: pd.factorize(frame[c], sort=True)[0] for c in texts}
                        ).to_numpy(float)


def _calendar(frame, starts):
    """Train on 6 months, validate on the next one, test on the one after."""
    month = frame["year"] * 12 + frame["month"]
    month = (month - month.min()).to_numpy()
    return [np.searchsorted(month, [m, m + 6, m + 7, m + 8]) for m in starts]


def _bike(frame):
    """Hourly bike rentals. Every second month of two years."""
    X = _numbers(frame.drop(columns=["count", "year", "month"]))
    return X, frame["count"].to_numpy(float), _calendar(frame, range(0, 17, 2))


def _electricity(frame):
    """Whether the price of electricity goes up, every half hour."""
    X = _numbers(frame.drop(columns=["class", "date"]))
    y = (frame["class"] == "UP").to_numpy(int)
    return X, y, [np.array([0, 4000, 5000, 7000]) + s for s in range(0, 36001, 4500)]


def _beijing(frame):
    """Hourly air pollution. Every fifth month of five years, so that the seasons vary."""
    X = _numbers(frame.drop(columns=["pm2.5", "year", "month", "day"]))
    return X, frame["pm2.5"].to_numpy(float), _calendar(frame, range(0, 41, 5))
