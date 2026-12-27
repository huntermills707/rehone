"""Tables from the results of run.py. See README.md for the questions.

    python benchmarks/analyze.py OUT [--seeds 30] [--quick] [--seconds]

Two arms are compared by the ratio of their losses: averaged over the months of a seed,
with a 95% t interval over the seeds. -1% means a loss that is 1% lower. Month 0, where all
arms are the same, doesn't count.
"""

import argparse
import json
import sys
from itertools import product
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import t as student

from data import DATASETS, MONTHS

MODELS = ("lightgbm", "net")
ARMS = ("default", "keep", "fresh", "warm", "greedy", "reference", "checked")
LIMIT = 1.0  # %: less than this above `fresh` counts as the same


def load(folder, models, seeds, n_months):
    """All results, and a text for each one that is missing or incomplete."""
    frames, missing, origins = [], [], set()
    for name, model, seed in product(DATASETS, models, range(seeds)):
        file = folder / f"{name}-{model}-{seed}.json"
        if not file.exists():
            missing.append(file.stem)
            continue
        content = json.loads(file.read_text())
        origins.add(json.dumps([content.get("code"), content.get("versions")]))
        frame = pd.DataFrame(content["rows"])
        expected = {(0, "default"), (0, "start"), *product(range(1, n_months), ARMS)}
        found = list(zip(frame["month"], frame["arm"]))
        if set(found) != expected or len(found) != len(expected) or not np.isfinite(
                frame["loss"]).all():
            missing.append(f"{file.stem} (incomplete)")
        frames.append(frame.assign(dataset=name, model=model, seed=seed))
    if len(origins) > 1:
        missing.append("The results come from different code or package versions:\n"
                       + "\n".join(origins))
    return pd.concat(frames, ignore_index=True) if frames else None, missing


def differences(rows, arm, other, column="loss"):
    """How much higher the loss of an arm is, in %: a row per seed, a column per dataset."""
    loss = rows.pivot_table(column, ["dataset", "seed", "month"], "arm")
    ratio = 100 * (loss[arm] / loss[other] - 1)
    return ratio.groupby(["dataset", "seed"]).mean().unstack("dataset")


def interval(values):
    """The mean, and its 95% t interval."""
    values = np.asarray(values, float)
    if len(values) < 2:
        return values.mean(), -np.inf, np.inf
    half = student.ppf(0.975, len(values) - 1) * values.std(ddof=1) / len(values) ** 0.5
    return values.mean(), values.mean() - half, values.mean() + half


def verdict(values, limit):
    _, low, high = interval(values)
    return "yes" if high < limit else "no" if low > limit else "undecided"


def text(values):
    mean, low, high = interval(values)
    return f"{mean:+.2f}% [{low:+.2f}, {high:+.2f}]"


def comparison(rows, arm, other, column="loss"):
    """A cell per dataset, and one for all of them with equal weight."""
    table = differences(rows, arm, other, column)
    cells = {name: text(table[name]) for name in DATASETS if name in table}
    return {**cells, "all": text(table.mean(axis=1))}


def show(title, table):
    print(f"\n{title}\n")
    print(pd.DataFrame(table).T.to_string())


def relative_cost(rows):
    """The cost of every arm against that of `fresh`: the mean over the datasets."""
    cost = rows.pivot_table("cost", "arm", "dataset")
    return (cost / cost.loc["fresh"]).mean(axis=1)


def failed_trials(rows):
    """Trials fail if a net diverges. More than a few need a look at the logs."""
    searches = rows.dropna(subset=["outcomes"])
    failed = searches["outcomes"].apply(lambda outcomes: outcomes.count("failed"))
    print(f"\nFailed trials: {failed.sum()} of {searches['outcomes'].apply(len).sum()}")
    for (name, seed), n in failed.groupby([searches["dataset"], searches["seed"]]).sum(
            ).items():
        if n:
            print(f"   {name}, seed {seed}: {n}")


def questions(rows):
    late = sorted(rows["month"].unique())[-3:]
    moved = rows[(rows["dataset"] == "shifting") & rows["month"].isin(late)]
    others = rows[rows["dataset"] != "shifting"]
    stale = differences(moved, "warm", "keep")["shifting"]
    rest = differences(others, "warm", "keep").mean(axis=1)
    print("1. Is `warm` better than `keep`? (yes: the whole interval is below 0)")
    print(f"   shifting, last three months: {verdict(stale, 0):9} {text(stale)}")
    print(f"   the other datasets:          {verdict(rest, 0):9} {text(rest)}")

    cost = relative_cost(rows)
    print(f"2. Is the loss less than {LIMIT:g}% above that of `fresh`, at a lower cost?")
    for arm in ("warm", "greedy"):
        above = differences(rows, arm, "fresh").mean(axis=1)
        print(f"   {arm:6} {verdict(above, LIMIT):9} {text(above)}, "
              f"at {cost[arm]:.0%} of the cost")

    relative = rows.pivot_table("loss_later", ["dataset", "seed", "month"], "arm")
    average = relative[["warm", "keep"]].div(relative["default"], axis=0).groupby(
        "dataset").mean().mean()
    better = average.idxmin()
    above = differences(rows, "checked", better, "loss_later").mean(axis=1)
    share = (rows.loc[rows["arm"] == "checked", "used"] == "warm").mean()
    print(f"3. Is the loss of `checked` less than {LIMIT:g}% above that of `{better}`, the "
          "better of `warm` and `keep`?")
    print(f"   {verdict(above, LIMIT):9} {text(above)}; it used `warm` in {share:.0%} of "
          "the months")


def tables(rows):
    base = rows[rows["arm"] == "default"].set_index(["dataset", "seed", "month"])["loss"]
    rows = rows.join(base.rename("base"), on=["dataset", "seed", "month"])
    rows["relative"] = rows["loss"] / rows["base"]
    show("Loss, divided by that of the defaults", rows.pivot_table(
        "relative", "arm", "dataset").loc[list(ARMS[1:-1]), list(DATASETS)].round(3).T)
    pairs = [("warm", "keep"), ("warm", "fresh"), ("greedy", "fresh"), ("greedy", "keep"),
             ("keep", "fresh"), ("reference", "fresh"), ("reference", "keep")]
    result = {f"{a} against {b}": comparison(rows, a, b) for a, b in pairs}
    for other in ("warm", "keep"):
        result[f"checked against {other} (later rows)"] = comparison(
            rows, "checked", other, "loss_later")
    show("Difference in loss, with 95% intervals", result)
    show("`keep` against `fresh`, month by month", {
        month: comparison(part, "keep", "fresh") for month, part in rows.groupby("month")})
    cost = rows.pivot_table("cost", "arm", "dataset").loc[list(ARMS), list(DATASETS)]
    cost["all, against fresh"] = relative_cost(rows)
    show("Cost per month: trees for lightgbm, gradient updates for net", cost.round(2).T)
    outcomes = rows.dropna(subset=["outcomes"]).groupby("arm")["outcomes"].apply(
        lambda lists: pd.Series(lists.sum()).value_counts() / len(lists))
    show("Trials per search", outcomes.unstack().fillna(0).round(1).T)


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("out", type=Path)
    parser.add_argument("--seeds", type=int, default=30)
    parser.add_argument("--models", nargs="+", default=MODELS)
    parser.add_argument("--quick", action="store_true", help="the results of --quick")
    parser.add_argument("--seconds", action="store_true",
                        help="only the seconds, from a run with one job at a time")
    args = parser.parse_args()
    kind, seeds, n_months = ("quick", 1, 5) if args.quick else (
        "full", args.seeds, MONTHS)
    rows, missing = load(args.out / kind, args.models, seeds, n_months)
    if missing:
        sys.exit(f"{len(missing)} results are missing, so there are no tables:\n"
                 + "\n".join(missing))
    first = rows["month"] == 0
    for model, part in rows[~first].groupby("model"):
        print(f"\n===== {model} =====\n")
        if args.seconds:
            show("Seconds per month", part.pivot_table("seconds", "arm", "dataset").loc[
                list(ARMS), list(DATASETS)].round(1).T)
        else:
            questions(part)
            tables(part)
            failed_trials(part)


if __name__ == "__main__":
    main()
