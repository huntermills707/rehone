"""The best config of an earlier session as an incumbent, without Ray."""

import json
import subprocess
import sys

import pytest
from mlflow.tracking import MlflowClient
from optuna.distributions import CategoricalDistribution as Choice
from optuna.distributions import FloatDistribution as Float
from optuna.distributions import IntDistribution as Int
from sklearn.ensemble import AdaBoostRegressor, RandomForestClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeRegressor
from test_boosters import lightgbm
from test_seeds import parent, stored
from test_sessions import TrialRecord, read, record
from toys import Scripted

from rehone import _recording
from rehone._recording import model_type
from rehone._seeds import Parent, first_best, restore, same_config

pytestmark = pytest.mark.filterwarnings("ignore:Choices for a categorical")
SIZES = "hidden_layer_sizes"


def restored(config, estimator, space=None, kind=None):
    """An earlier config, as MLflow gives it back, for the estimator."""
    session = Parent("a", [], stored(config), kind or model_type(estimator))
    return restore(session, space or {}, estimator, model_type(estimator))


def refused(*args, **options):
    with pytest.raises(ValueError, match="as incumbent") as error:
        restored(*args, **options)
    return str(error.value)


# Which config

def tied(n_trials=3, x=0.5):
    return [TrialRecord({"x": x + n}, [(30, 0.9)], True, "completed")
            for n in range(n_trials)]


def recorded_best(best):
    """A session with tied trials whose run names this best config."""
    run_id = record(trials=tied())
    MlflowClient().log_param(run_id, "best_params", best)
    return run_id


def test_recorded_best_of_equal_scores(store):
    parents, _ = read(recorded_best(json.dumps({"x": 1.5})))
    best = first_best(parents)
    assert best.best == {"x": 1.5} and best.run_id == parents[0].run_id
    assert best.model_type == "library.Model" and best.trials == []


@pytest.mark.parametrize("text", ['{"x": 1.5, "y": "aaa', "", "[1.5]"])
def test_best_params_that_cannot_be_read(store, text):
    parents, _ = read(recorded_best(text))
    assert first_best(parents).best == {"x": 0.5}


def test_best_params_that_mlflow_cut_off(store, monkeypatch):
    """The first of equal scores in trials.json instead."""
    trials = tied()
    for trial in trials:
        trial.config["long"] = "a" * 7000
    with _recording.session(
            MlflowClient(), "0", space={}, settings={},
            tags={"rehone.session": "HoldoutSearch"}) as session:
        for trial in trials[1:]:
            session.add(trial)
        session.add_best(trials[2])
    text = MlflowClient().get_run(session.run_id).data.params["best_params"]
    assert len(text) < 7000
    assert first_best(read(session.run_id)[0]).best == trials[1].config


def test_interrupted_parent(store):
    """No best_params: the highest score counts, whatever the order."""
    trials = [TrialRecord({"x": x}, [(30, x)], outcome=outcome)
              for x, outcome in ((0.2, "completed"), (0.6, "completed"),
                                 (0.4, "completed"), (0.9, "pruned"))]
    parents, _ = read(record(trials=trials, error=KeyboardInterrupt()))
    assert parents[0].best is None
    assert first_best(parents).best == {"x": 0.6}


def test_parent_without_completed_trials():
    pruned = {"config": {"x": 9}, "outcome": "pruned", "score": None}
    parents = [Parent("empty", []), Parent("pruned", [pruned]),
               parent("a", (1, {"x": 1}), (2, {"x": 2})), parent("b", (3, {}))]
    best = first_best(parents)
    assert (best.run_id, best.best) == ("a", {"x": 2})
    assert first_best(parents[:2]) is None


# Restoring it

def test_numbers_are_used_as_recorded():
    """Also outside the space, and of another type than it gives."""
    space = {"max_features": Float(0.1, 1.0), "max_depth": Int(2, 5)}
    config = restored({"max_features": 1, "max_depth": 50, "criterion": "gini",
                       "bootstrap": True, "max_leaf_nodes": None},
                      RandomForestClassifier(), space)
    assert config == {"max_features": 1, "max_depth": 50, "criterion": "gini",
                      "bootstrap": True, "max_leaf_nodes": None}
    assert type(config["max_features"]) is int
    config = restored({"max_features": 1.0}, RandomForestClassifier())
    assert type(config["max_features"]) is float


@pytest.mark.parametrize("space, own", [
    ({SIZES: Choice([(5,), (100, 50)])}, (7,)), ({}, (100, 50)),
    ({SIZES: Choice([(5,)])}, (100, 50))])
def test_tuple(space, own):
    config = restored({SIZES: (100, 50)}, MLPClassifier(own), space)
    assert config == {SIZES: (100, 50)}


@pytest.mark.parametrize("space", [
    {}, {SIZES: Choice([(5,), (100, 51)])}, {SIZES: Choice([(100, 50.0)])},
    {SIZES: Int(1, 100)}])
def test_tuple_found_nowhere(space):
    message = refused({SIZES: (100, 50)}, MLPClassifier(), space)
    assert repr(SIZES) in message and "[100, 50]" in message
    assert "'a'" in message


# Written in another order than the numbers have as text
WEIGHTS = {i: i + 1 for i in range(12)}


@pytest.mark.parametrize("space, own", [
    ({"class_weight": Choice([None, WEIGHTS])}, None), ({}, WEIGHTS)])
def test_dict_with_numbers_as_keys(space, own):
    config = restored({"class_weight": WEIGHTS},
                      RandomForestClassifier(class_weight=own), space)
    assert config == {"class_weight": WEIGHTS}
    assert "'class_weight'" in refused(
        {"class_weight": {0: 5, 1: 1}}, RandomForestClassifier(
            class_weight=own), space)


def test_lightgbm_parameter_that_get_params_does_not_list():
    model = lightgbm()
    assert "max_bin" not in model.get_params()
    config = restored({"max_bin": 63, "num_leaves": 9}, model)
    assert config == {"max_bin": 63, "num_leaves": 9}
    assert "max_bin" not in model.get_params()


def test_parameter_that_the_estimator_does_not_accept():
    assert "'gone'" in refused({"gone": 1}, RandomForestClassifier())
    # A stage that isn't there any more, though the type of model is the same
    config = {"estimator__max_depth": 3}
    assert restored(config, AdaBoostRegressor(DecisionTreeRegressor()))
    assert "estimator__max_depth" in refused(config, AdaBoostRegressor())


def test_another_type_of_model():
    """LightGBM would accept any name."""
    message = refused({"max_leaves": 5}, lightgbm(),
                      kind="xgboost.sklearn.XGBClassifier")
    assert "xgboost.sklearn.XGBClassifier" in message
    assert "lightgbm.sklearn.LGBMClassifier" in message


def test_pipeline_stays_as_it_is():
    pipeline = Pipeline([("scale", StandardScaler()), ("model", Scripted())])
    config = {"scale": "passthrough", "model__final": 3}
    assert restored(config, pipeline) == config
    assert pipeline["model"].final == 0.0
    assert isinstance(pipeline["scale"], StandardScaler)


# The same config

@pytest.mark.parametrize("one, other, own, expected", [
    ({"final": 0.5}, {"final": 0.5}, {}, True),
    ({"final": 0.5}, {"final": 0.6}, {}, False),
    ({"final": 1}, {"final": 1.0}, {}, False),
    ({"final": 1}, {"final": True}, {}, False),
    # Added since, or no longer searched
    ({"final": 1}, {"final": 1, "wait": 2}, {"wait": 2}, True),
    ({"final": 1}, {"final": 1, "wait": 2}, {"wait": 3}, False),
    ({"final": 1, "early": 4}, {"final": 1}, {"early": 4}, True),
    ({"final": 1, "early": 4}, {"final": 1}, {}, False),
    ({"final": 1, "early": None}, {"final": 1}, {}, True),
    # A tuple that moved from the space to the estimator
    ({"final": 1, "early": (5, 3)}, {"final": 1}, {"early": (5, 3)}, True),
    ({"early": WEIGHTS}, {"final": 1}, {"final": 1, "early": WEIGHTS}, True),
    # The estimator's own value can't be compared
    ({"final": 1, "early": 4}, {"final": 1}, {"early": Scripted()}, False)])
def test_same_config(one, other, own, expected):
    model = Scripted(**own)
    assert same_config(one, other, model) is expected
    assert same_config(other, one, model) is expected


def test_parameter_that_get_params_does_not_list_differs():
    assert not same_config({"max_bin": 255, "num_leaves": 9},
                           {"num_leaves": 9}, lightgbm())


def test_needs_neither_mlflow_nor_ray():
    code = ("import sys\n"
            "from sklearn.linear_model import Ridge\n"
            "from rehone._seeds import *\n"
            "from rehone._seeds import Parent, first_best, restore\n"
            "found = first_best([Parent('a', [], {'alpha': 2}, 'Ridge')])\n"
            "assert restore(found, {}, Ridge(), 'Ridge') == {'alpha': 2}\n"
            "sys.exit(bool({'ray', 'mlflow'} & set(sys.modules)))")
    assert subprocess.run([sys.executable, "-c", code]).returncode == 0
