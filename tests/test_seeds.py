"""Choosing configs from earlier sessions, without MLflow or Ray."""

import json
import subprocess
import sys

import numpy as np
import pytest
from optuna.distributions import CategoricalDistribution as Choice
from optuna.distributions import FloatDistribution as Float
from optuna.distributions import IntDistribution as Int
from sklearn.preprocessing import StandardScaler

from rehone._seeds import Parent, choose, json_form

pytestmark = pytest.mark.filterwarnings("ignore:Choices for a categorical")

WIDE = {"x": Float(-1000, 1000)}


def stored(value):
    """What trials.json gives back."""
    return json.loads(json.dumps(value))


def parent(run_id, *trials):
    """A session with (score, config) for each completed trial."""
    return Parent(run_id, [
        {"config": stored(config), "outcome": "completed", "score": score,
         "last_score": score} for score, config in trials])


def numbered(run_id, *scores):
    """A session whose configs are its scores."""
    return parent(run_id, *((score, {"x": score}) for score in scores))


def fit(config, space, **own_values):
    """One earlier config in the space, and the warnings."""
    [seed], messages = choose([parent("a", (1, config))], space, own_values, 1)
    assert list(seed.config) == list(space)
    return seed.config, messages


def fit_value(value, distribution):
    config, messages = fit({"x": value}, {"x": distribution})
    assert not messages
    return config["x"]


def refused(config, space, **own_values):
    """The error for a config that doesn't fit."""
    with pytest.raises(ValueError, match="No earlier config") as error:
        choose([parent("a", (1, config))], space, own_values, 1)
    return str(error.value)


def picked(parents, n_seeds):
    seeds, messages = choose(parents, WIDE, {}, n_seeds)
    return [(s.parent, s.config["x"]) for s in seeds], messages


# Fitting to the current space

TEN = {i: i / 10 for i in range(12)}


@pytest.mark.parametrize("value, distribution, expected", [
    (5, Int(1, 9), 5), (5, Float(1, 9), 5.0), (5.0, Int(1, 9), 5),
    (0.25, Float(0, 1), 0.25), (0.001, Float(0.001, 0.1, log=True), 0.001),
    (0.1, Float(0.001, 0.1, log=True), 0.1), (64, Int(1, 64, log=True), 64),
    (1, Int(1, 9), 1), (9, Int(1, 9), 9), (0.5, Float(0, 1, step=0.1), 0.5),
    (0.5, Float(0.1, 0.9, step=0.2), 0.5), (7, Int(1, 9, step=2), 7),
    ((100, 50), Choice([(5,), (100, 50)]), (100, 50)),
    ({0: 1, 1: 5}, Choice([None, {0: 1, 1: 5}]), {0: 1, 1: 5}),
    (TEN, Choice([{0: 1}, TEN]), TEN),
    ({"a": 1, "2": 3}, Choice([{2: 3, "a": 1}]), {2: 3, "a": 1}),
    (None, Choice([1, None]), None), ("1", Choice([1, "1"]), "1"),
    (1, Choice([True, 1]), 1), (True, Choice([1, True]), True),
    (0.0, Choice([0, 0.1, 1]), 0), (0, Choice([0.0, 0.1]), 0.0),
    ([0.0, 1], Choice([(0, 1.0)]), (0, 1.0)),
])
def test_values_that_fit(value, distribution, expected):
    result = fit_value(value, distribution)
    assert result == expected and type(result) is type(expected)
    if hasattr(distribution, "choices"):
        assert any(result is choice for choice in distribution.choices)


@pytest.mark.parametrize("value, distribution, expected", [
    (0.1 + 6 * 0.1, Float(0.1, 0.7, step=0.1), 0.7),
    (3 * 0.1, Float(0, 0.3, step=0.1), 0.3),
    (0.1 + 7 * 0.7, Float(5, 20, step=1), 5.0),
    (0.1 + 7 * 0.7, Int(0, 20), 5), (0.1 + 7 * 0.7, Int(5, 20), 5)])
def test_rounding_errors_of_a_step(value, distribution, expected):
    """Optuna gives low + k * step, which can be next to the number meant."""
    assert value != expected
    result = fit_value(value, distribution)
    assert result == expected and type(result) is type(expected)


@pytest.mark.parametrize("value, distribution", [
    (0.7 + 1e-12, Float(0.1, 0.7)), (float("nan"), Float(0, 1, step=0.1)),
    (float("inf"), Float(0, 1, step=0.1)), (0.8, Float(0, 0.7, step=0.1)),
    (0.3, Float(0.01, 0.1)), (10, Int(1, 9)), (0, Int(1, 9)),
    (2.5, Int(1, 9)), (4, Int(1, 9, step=2)), (0.25, Float(0, 1, step=0.1)),
    (True, Int(0, 9)), (False, Float(0, 1)), (None, Int(1, 9)),
    ("5", Int(1, 9)), ([5], Int(1, 9)), (float("nan"), Float(0, 1)),
    (float("inf"), Int(0, 1)), (1, Choice([True, "1"])),
    (True, Choice([1, "true"])), (0.5, Choice([0, 1])),
    ([100, 50], Choice([(50, 100)])),
])
def test_values_that_do_not_fit(value, distribution):
    assert "'x': earlier values" in refused({"x": value}, {"x": distribution})


def test_json_form():
    assert json_form(np.float64(2)) == json_form(np.int64(2)) == json_form(2)
    assert json_form(np.bool_(True)) == json_form(True) != json_form(1)
    assert json_form(TEN) == json_form(stored(TEN))
    for value in (StandardScaler(), np.arange(3), object(), {np.int64(1): 2},
                  np.float32, float):
        assert json_form(value) is None


def test_narrower_range():
    """The next best is used, and the warning names what caused it."""
    space = {"learning_rate": Float(0.01, 0.1), "leaves": Int(2, 9)}
    session = parent(
        "a", (0.9, {"learning_rate": 0.3, "leaves": 3}),
        (0.8, {"learning_rate": 0.2, "leaves": 3}),
        (0.7, {"learning_rate": 0.05, "leaves": 3}),
        (0.6, {"learning_rate": 0.05, "leaves": 300}))
    [seed], [message] = choose([session], space, {}, 1)
    assert seed.config == {"learning_rate": 0.05, "leaves": 3}
    assert ": 2, because of 'learning_rate'" in message
    _, messages = choose([session], space, {}, 2)
    [message] = [m for m in messages if m.startswith("Skipped")]
    assert ": 3, because of 'learning_rate', 'leaves'" in message


# Parameters added or removed

@pytest.mark.parametrize("own, expected", [
    (31, 31), (np.int64(31), 31), (31.0, 31), (np.float32(31), 31)])
def test_added_parameter(own, expected):
    config, messages = fit({"x": 1}, {"x": Int(0, 9), "new": Int(8, 128)},
                           new=own)
    assert config == {"x": 1, "new": expected}
    assert type(config["new"]) is int and not messages


def test_added_choice():
    space = {"x": Int(0, 9), "new": Choice([0, 0.1, 1])}
    for own in (0.0, np.float64(0), np.int64(0)):
        config, _ = fit({"x": 1}, space, new=own)
        assert config["new"] == 0 and type(config["new"]) is int
    sizes = Choice([(5, 3)])
    config, _ = fit({"x": 1}, {"x": Int(0, 9), "new": sizes}, new=[5, 3])
    assert config["new"] is sizes.choices[0]


@pytest.mark.parametrize("own", [None, -1, 2.5, True, StandardScaler()])
def test_added_parameter_without_a_usable_value(own):
    space = {"x": Int(0, 9), "max_depth": Int(2, 20)}
    message = refused({"x": 1}, space, max_depth=own)
    assert "'max_depth' is new in the search space" in message
    assert f"has {own!r}, which" in message and "Set it on the est" in message


def test_added_choice_that_json_cannot_hold():
    space = {"x": Int(0, 9), "scaler": Choice(["passthrough", None])}
    assert "StandardScaler()" in refused({"x": 1}, space,
                                         scaler=StandardScaler())


def test_error_lists_every_parameter():
    space = {"x": Int(0, 9), "a": Int(2, 20), "b": Int(0, 1)}
    message = refused({"x": 10}, space, a=None)
    assert all(f"{name!r}" in message for name in space)
    assert "has no value. Set it" in message


def test_error_gives_both_reasons_for_a_parameter():
    """One parent has a value outside the space, the other has none."""
    parents = [parent("a", (1, {"x": 1, "depth": 50})), parent("b", (1, {"x": 1}))]
    space = {"x": Int(0, 9), "depth": Int(2, 20)}
    with pytest.raises(ValueError) as error:
        choose(parents, space, {"depth": None}, 1)
    assert "earlier values such as 50" in str(error.value)
    assert "has None, which" in str(error.value)
    assert "Set it on the estimator" in str(error.value)
    parents.append(parent("c", (1, {"x": 1, "depth": 5})))
    _, [message] = choose(parents, space, {"depth": None}, 1)
    assert message.endswith(": 2, because of 'depth'")


@pytest.mark.parametrize("library, model, added", [
    ("lightgbm", "LGBMClassifier", "max_bin"),
    ("lightgbm", "LGBMClassifier", "max_depth"),
    ("xgboost", "XGBClassifier", "max_depth")])
def test_plain_models(library, model, added):
    model = getattr(pytest.importorskip(library), model)()
    space = {"learning_rate": Float(0.01, 1), added: Int(2, 300)}
    earlier = {"learning_rate": 0.5}
    message = refused(earlier, space, **model.get_params())
    assert f"{added!r} is new" in message
    if added != "max_bin":
        assert repr(model.get_params()[added]) in message
    config, _ = fit(earlier, space, **model.set_params(
        **{added: 9}).get_params())
    assert config[added] == 9


def test_every_name_changed():
    space = {"model__leaves": Int(2, 9), "model__depth": Int(2, 9)}
    message = refused({"leaves": 3, "depth": 4}, space, model__leaves=5,
                      model__depth=5)
    assert ("have 'leaves', 'depth', but the search space has "
            "'model__leaves', 'model__depth'") in message


@pytest.mark.parametrize("own, warned", [
    ({"subsample": 1.0}, True), ({}, True), ({"subsample": None}, True),
    ({"subsample": StandardScaler()}, True), ({"subsample": 0.7}, False),
    ({"subsample": np.float64(0.7)}, False)])
def test_removed_parameter(own, warned):
    config, messages = fit({"x": 1, "subsample": 0.7}, {"x": Int(0, 9)}, **own)
    assert config == {"x": 1}
    assert len(messages) == warned
    assert not warned or "'subsample'" in messages[0]


def test_removed_whole_number():
    assert not fit({"x": 1, "gone": 0.0}, {"x": Int(0, 9)}, gone=0)[1]


def test_removed_parameter_of_a_config_that_is_not_used():
    session = parent("a", (0.9, {"x": 1}), (0.8, {"x": 2, "gone": 1}),
                     (0.7, {"x": 99, "gone": 1}))
    _, messages = choose([session], {"x": Int(0, 9)}, {}, 1)
    assert messages == []


# Order, duplicates and the cut

def test_small_and_large_session():
    large = numbered("large", *range(200))
    small = numbered("small", *(-n for n in range(1, 5)))
    seeds, messages = picked([small, large], 4)
    assert seeds == [("small", -1), ("large", 199), ("small", -2),
                     ("large", 198)]
    assert messages == []


def test_more_parents_than_seeds():
    parents = [numbered(name, n) for n, name in enumerate("abc")]
    assert picked(parents, 2)[0] == [("a", 0), ("b", 1)]


def test_equal_scores():
    """Ranks 1, 1 and 3, so the other parent's second best goes third."""
    a = parent("a", (0.9, {"x": 1}), (0.9, {"x": 2}), (0.8, {"x": 3}))
    b = numbered("b", 11, 10)
    assert picked([a, b], 5)[0] == [
        ("a", 1), ("a", 2), ("b", 11), ("b", 10), ("a", 3)]


def test_only_completed_trials():
    session = numbered("a", 1, 2)
    for outcome in ("pruned", "failed"):
        session.trials.append({"config": {"x": 50}, "outcome": outcome,
                               "score": None, "last_score": 50})
    assert picked([session], 2)[0] == [("a", 2), ("a", 1)]


def test_same_config_in_two_parents():
    a, b = numbered("a", 5, 4), numbered("b", 5.0, 3)
    seeds, messages = picked([a, b], 3)
    assert seeds == [("a", 5), ("a", 4), ("b", 3)]
    assert messages == []


def test_same_step_of_two_grids():
    """0.6 is 0.1 + 5 * 0.1, but not 0 + 6 * 0.1."""
    assert 0.1 + 5 * 0.1 != 6 * 0.1
    parents = [parent("a", (1, {"x": 0.1 + 5 * 0.1})),
               parent("b", (2, {"x": 6 * 0.1}), (1, {"x": 0.5}))]
    seeds, messages = choose(parents, {"x": Float(0, 1, step=0.1)}, {}, 2)
    # As Optuna gives them in the current space
    assert [s.config["x"] for s in seeds] == [6 * 0.1, 0.5]
    assert messages == []


def test_configs_that_become_the_same():
    session = parent("a", (3, {"x": 1, "gone": 1}), (2, {"x": 1, "gone": 2}),
                     (1, {"x": 2, "gone": 1}))
    seeds, messages = picked([session], 2)
    assert seeds == [("a", 1), ("a", 2)]
    assert len(messages) == 1


def test_fewer_than_asked_for():
    seeds, [message] = picked([numbered("a", 1, 2)], 5)
    assert len(seeds) == 2 and "2 of 5" in message


def test_parent_without_completed_trials():
    empty = [Parent("empty-1", []), Parent("empty-2", [])]
    seeds, [message] = picked([empty[0], numbered("a", 1), empty[1]], 1)
    assert seeds == [("a", 1)]
    assert "empty-1, empty-2" in message
    with pytest.raises(ValueError, match="No completed trials in empty-1"):
        picked(empty, 1)
    failed = Parent("failed", [{"config": {"x": 1}, "outcome": "failed",
                                "score": None, "last_score": None}])
    with pytest.raises(ValueError, match="all its trials failed"):
        picked([failed], 1)


def test_each_warning_is_given_once():
    old = {"gone": 1, "also": 2}
    parents = [parent(name, (3, {"x": 99, **old}), (2, {"x": n, **old}),
                      (1, {"x": 98, **old})) for n, name in enumerate("ab")]
    seeds, messages = choose([*parents, Parent("c", [])], {"x": Int(0, 9)},
                             {}, 5)
    assert len(seeds) == 2
    assert [m.split()[0] for m in messages] == ["No", "Skipped", "The", "No"]
    assert ": 4, because of 'x'" in messages[1]
    assert "'gone', 'also'" in messages[3]


def test_needs_neither_mlflow_nor_ray():
    code = ("import sys, rehone._seeds; "
            "sys.exit(bool({'ray', 'optuna', 'mlflow'} & set(sys.modules)))")
    assert subprocess.run([sys.executable, "-c", code]).returncode == 0
