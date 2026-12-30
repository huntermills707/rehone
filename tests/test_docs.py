"""The examples in docs/api.md and README.md, as written there."""

import os
import re
import sys
from pathlib import Path

import numpy as np
import optuna
import pytest
import sklearn.model_selection
from sklearn.datasets import make_classification
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import StandardScaler
from test_sessions import TrialRecord, record
from toys import MadeUpBooster, Scripted

import rehone

ROOT = Path(__file__).resolve().parents[1]
API = (ROOT / "docs/api.md").read_text()


def table(start, end):
    return dict(re.findall(r"^\| ([^|]+?) \| `(.+?)`[^|]*\|$",
                           API.split(start)[1].split(end)[0], re.M))


TABLE = table("### Validation and groups", "Choosing a split that doesn't")
FOLDS = table("### Folds", "- **A whole number never")

pytestmark = [pytest.mark.usefixtures("ray_cluster", "store"),
              pytest.mark.filterwarnings("ignore")]


@pytest.fixture
def names(tmp_path, monkeypatch):
    """What the examples leave out: imports and data."""
    lightgbm = pytest.importorskip("lightgbm")
    pytest.importorskip("imblearn")
    from imblearn import pipeline, under_sampling

    monkeypatch.setenv("RAY_STORAGE", str(tmp_path / "ray"))
    X, y = make_classification(300, 6, weights=[0.7], random_state=0)
    return {**vars(sklearn.model_selection), **vars(optuna.distributions),
            **{name: getattr(rehone, name) for name in rehone.__all__},
            "np": np, "X": X, "y": y, "X_new": X[:5],
            "LGBMClassifier": lightgbm.LGBMClassifier,
            "Pipeline": pipeline.Pipeline, "StandardScaler": StandardScaler,
            "RandomForestClassifier": RandomForestClassifier,
            "RandomUnderSampler": under_sampling.RandomUnderSampler,
            "OtherBooster": MadeUpBooster,
            "customer_ids": np.arange(300) // 10,
            "dates": np.datetime64("2026-10-01") + np.arange(300) // 4}


def example(title):
    return re.search(rf"\*\*{title}\*\*\n\n```python\n(.*?)```", API, re.S)[1]


def quick(code):
    """The same example with fewer trials."""
    code = re.sub(r"n_trials=\d+", "n_trials=6", code)
    return re.sub(r"(HoldoutSearch\((?:(?!n_trials).)*?)\)(\.fit|\n)",
                  r"\1, n_trials=6)\2", code)


def test_simplest(names):
    exec(quick(example("Simplest, all local")), names)
    search = names["search"]
    assert len(search.cv_results_["params"]) == 6
    assert search.best_estimator_.booster_.num_trees() == 300


def test_simplest_with_xgboost(names):
    xgboost = pytest.importorskip("xgboost")
    names["LGBMClassifier"] = xgboost.XGBClassifier
    code = example("Simplest, all local").replace("num_leaves", "max_depth")
    exec(quick(code.replace("(8, 128)", "(2, 5)")), names)
    booster = names["search"].best_estimator_.get_booster()
    assert booster.num_boosted_rounds() == 300


@pytest.mark.parametrize("library", ["lightgbm", "xgboost"])
def test_imbalanced_pipeline(names, library):
    code = quick(example("Imbalanced data in a pipeline"))
    if library == "xgboost":
        names["LGBMClassifier"] = pytest.importorskip("xgboost").XGBClassifier
        code = code.replace("num_leaves", "max_depth").replace("8, 128", "2, 5")
    exec(code.replace("HoldoutSearch(", "search = HoldoutSearch("), names)
    assert 0 < names["search"].best_score_ < 1.001


@pytest.fixture
def my_nets(names, no_ray, tmp_path, monkeypatch):
    """The module of the example in a file that Ray finds, once started."""
    pytest.importorskip("skorch")
    from skorch import NeuralNetClassifier

    code = re.search(r"```python\n(# my_nets.py\n.*?)```", API, re.S)[1]
    folder = tmp_path / "code"
    folder.mkdir()
    (folder / "my_nets.py").write_text(code)
    monkeypatch.syspath_prepend(folder)
    monkeypatch.setenv("PYTHONPATH", str(folder), prepend=os.pathsep)
    names["NeuralNetClassifier"] = NeuralNetClassifier
    yield names
    sys.modules.pop("my_nets", None)


def test_neural_net(my_nets):
    exec(quick(example("A neural net")), my_nets)
    search = my_nets["search"]
    assert set(search.cv_results_["steps"]) <= {3, 9, 27, 30}
    assert len(search.best_estimator_.history) == 30


def test_readme_neural_net(my_nets):
    """The module there is any one that needs no arguments."""
    code = re.search(r"## Neural nets\n.*?```python\n(.*?)```",
                     (ROOT / "README.md").read_text(), re.S)[1]
    file = Path("code/my_nets.py")
    file.write_text(file.read_text().replace("self, inputs,", "self, inputs=6,"))
    exec(quick(code), my_nets)
    assert len(my_nets["search"].best_estimator_.history) == 30


def test_library_rehone_does_not_know(names):
    names["space"] = {"rounds": optuna.distributions.IntDistribution(20, 40)}
    exec(quick(example("A library rehone doesn't know")), names)


@pytest.mark.parametrize("title", ["One customer never on both sides",
                                   "Validate on the last month"])
def test_splitter_examples(names, title):
    names["space"] = {"num_leaves": optuna.distributions.IntDistribution(4, 9)}
    exec(quick(example(title)), names)


def test_next_month(names, store):
    """Both searches start from last month's session."""
    names.update(X_new=names["X"], y_new=names["y"], where={
        "mlflow_config": rehone.MLflowConfig(store, "churn")})
    exec(quick(example("Imbalanced data in a pipeline")), names)
    exec("HoldoutSearch(pipeline, space, data_label='prod', n_trials=4, "
         "enable_pruning=False, **where).fit(X, y)", names)
    exec(quick(example("Next month: warm or greedy")), names)
    assert len(names["parents"]) == 1
    assert len(names["warm"].cv_results_["params"]) == 6
    assert len(names["greedy"].cv_results_["params"]) == 3


def test_readme_retraining(names):
    blocks = dict(re.findall(r"## (Searching|Retraining)\n.*?```python\n(.*?)```",
                             (ROOT / "README.md").read_text(), re.S))
    names.update(X_new=names["X"], y_new=names["y"])
    exec(quick(blocks["Searching"].replace("search.best_estimator_", "#")),
         names)
    exec(quick(blocks["Retraining"]), names)
    assert names["parents"] == [names["search"].run_id_]
    assert len(names["warm"].cv_results_["params"]) == 6
    assert 1 <= len(names["greedy"].cv_results_["params"]) <= 3


@pytest.fixture
def greedy(names):
    """A search whose parent's best config is not the best one now."""
    a, b = (TrialRecord({"num_leaves": leaves}, [(None, score)], True,
                        "completed") for leaves, score in ((9, 1), (2, 0)))
    parent = record(trials=[a, b], **{
        "rehone.model_type": "lightgbm.sklearn.LGBMClassifier"})
    X, y = names["X"], names["y"]
    # Scored so that 2 leaves are always the best
    search = rehone.HoldoutSearch(
        names["LGBMClassifier"](n_estimators=5, verbose=-1),
        {"num_leaves": optuna.distributions.IntDistribution(2, 9)},
        scoring=fewest_leaves, mode="greedy", parents=[parent],
        n_seeds=2).fit(X, y)
    deployed = []
    names.update(greedy=search, X_test=X, y_test=y, deploy=deployed.append,
                 production_model=names["LGBMClassifier"](
                     n_estimators=5, num_leaves=2, verbose=-1).fit(X, y))
    return search, parent, deployed


def fewest_leaves(model, X, y):
    return -model.num_leaves


def test_last_months_config(names, greedy):
    search, parent, deployed = greedy
    code = example("Compare with last month's config")
    exec(code, names)
    assert deployed == [search.best_estimator_]
    assert names["in_use"] == search.run_id_
    exec(code.replace("0.005", "100"), names)
    assert deployed[1] is names["result"].incumbent
    assert deployed[1].num_leaves == 9
    assert names["in_use"] == parent


def test_production(names, greedy):
    search, _, deployed = greedy
    code = example("Compare with production")
    exec(code, names)  # an equal model
    assert deployed == [] and names["result"].gain == 0
    names["production_model"] = names["production_model"].set_params(
        num_leaves=3)
    exec(code, names)
    assert deployed == [search.best_estimator_]


def test_readme_comparison(names, greedy):
    code = re.search(r"## Is the new model better\?\n.*?```python\n(.*?)```",
                     (ROOT / "README.md").read_text(), re.S)[1]
    exec(code, names)
    assert names["model"] is greedy[0].best_estimator_


def test_readme(names):
    code = re.search(r"## Searching\n\n```python\n(.*?)```",
                     (ROOT / "README.md").read_text(), re.S)[1]
    exec(quick(code), names)


def test_small_data(names):
    code = example("Small data, cross-validated")
    exec(quick(code.replace("CVSearch(", "search = CVSearch(")), names)
    assert len(names["search"].cv_results_["split4_test_score"]) == 6


def test_thorough_once(names):
    names.update(X_new=names["X"], y_new=names["y"])
    exec(quick(example("Thorough once, quick every month")), names)
    assert len(names["quick"].cv_results_["params"]) == 3


def test_readme_small_data(names):
    code = re.search(r"## Small data\n.*?```python\n(.*?)```",
                     (ROOT / "README.md").read_text(), re.S)[1]
    exec(quick(code), names)
    assert (names["search"].cv_results_["std_test_score"] >= 0).all()


def test_readme_links():
    """PyPI shows README.md alone, so its links must be full addresses."""
    def prose(file):
        return re.sub(r"^```.*?^```", "", file.read_text(), flags=re.M | re.S)

    # [text](link), [text]: link and HTML
    links = re.findall(r"""(?:\]\(|^\[.+\]: *|(?:href|src)=")([^)"\s]*)""",
                       prose(ROOT / "README.md"), re.M)
    assert [link for link in links if not link.startswith("https://")] == []
    here = "https://github.com/huntermills707/rehone/blob/"
    ours = [link for link in links if link.startswith(here)]
    assert ours
    for link in ours:
        path, _, anchor = link.removeprefix(here + "main/").partition("#")
        assert (ROOT / path).is_file(), link
        headings = re.findall(r"^#+ (.+)$", prose(ROOT / path), re.M)
        # As GitHub makes them
        anchors = [re.sub(r"[^\w\- ]", "", heading.lower()).replace(" ", "-")
                   for heading in headings]
        assert not anchor or anchor in anchors, link


def test_tables_are_read():
    assert (len(TABLE), len(FOLDS)) == (6, 6)


@pytest.mark.parametrize("row", [r for r in FOLDS if r != "You want"])
def test_folds_table(names, row):
    """No Ray: `test_validation_table` shows that splitters reach it."""
    groups = names["customer_ids"] if "groups" in row else None
    folds = rehone.search._folds(eval(FOLDS[row], names), names["X"],
                                 names["y"], groups, True)
    assert len(folds) in (4, 5)


@pytest.mark.parametrize("row", [r for r in TABLE if r not in ("Your own rule", "You want")])
def test_validation_table(names, row):
    names["fold"] = np.where(np.arange(300) < 200, -1, 0)
    validation = eval(TABLE[row], names)
    groups = names["customer_ids"] if "groups" in row else None
    rehone.HoldoutSearch(
        Scripted(), {"final": optuna.distributions.FloatDistribution(0, 1)},
        validation=validation, n_trials=1, enable_pruning=False).fit(
            names["X"], names["y"], groups=groups)


def test_stratified_split_of_a_continuous_target():
    split = sklearn.model_selection.StratifiedShuffleSplit(n_splits=1)
    with pytest.raises(ValueError):
        rehone.search._split(split, np.zeros((9, 1)), np.arange(9) / 7, None)
