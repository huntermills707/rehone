import re
import warnings
from pathlib import Path

import pytest
from sklearn.ensemble import GradientBoostingRegressor, RandomForestClassifier
from sklearn.linear_model import Perceptron, SGDClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from toys import MadeUpBooster

from rehone import Resume, check_steps

MADE_UP = Resume(length="rounds", argument="previous")


def count_trees(model):
    return len(model.trees_)


class Forgetful:
    """An adapter that ignores the earlier model."""

    def full_length(self, model):
        return model.rounds

    def fit_to(self, model, previous, done, step, X, y):
        return MadeUpBooster(step - done).fit(X, y)


@pytest.fixture(autouse=True)
def any_warning_fails():
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        yield


def test_correct_adapter(regression):
    result = check_steps(MadeUpBooster(), *regression, steps=MADE_UP,
                         count=count_trees)
    assert result.predictions_match and result.steps_match
    assert result.largest_gap < 1e-9
    assert MadeUpBooster.log == [10, 10, 10, 30]


@pytest.mark.parametrize("offset", [0, 1e8])
def test_verdict_does_not_depend_on_the_targets_offset(regression, offset):
    class ForgetfulFromTheMean(Forgetful):
        def full_length(self, model):
            return 30

        def fit_to(self, model, previous, done, step, X, y):
            return GradientBoostingRegressor(n_estimators=step - done,
                                             random_state=0).fit(X, y)

    X, y = regression
    result = check_steps(MadeUpBooster(), X, y + offset, steps=MADE_UP)
    assert result.predictions_match
    result = check_steps(MadeUpBooster(), X, y + offset,
                         steps=ForgetfulFromTheMean())
    assert not result.predictions_match


def test_adapter_that_does_not_continue(regression):
    result = check_steps(MadeUpBooster(), *regression, steps=Forgetful(),
                         count=count_trees)
    assert result.predictions_match is False
    assert result.steps_match is False
    assert result.largest_gap > 1


def test_without_a_way_to_count(regression):
    result = check_steps(MadeUpBooster(), *regression, steps=MADE_UP)
    assert result.steps_match is None


def test_pipeline(regression):
    result = check_steps(make_pipeline(StandardScaler(), MadeUpBooster()),
                         *regression, steps=MADE_UP, count=count_trees)
    assert result.predictions_match and result.steps_match


@pytest.mark.parametrize("model", [SGDClassifier(random_state=0),
                                   Perceptron(random_state=0)])
def test_classifier_without_probabilities(model, three_classes):
    assert check_steps(model, *three_classes).predictions_match


def test_model_without_an_adapter(three_classes):
    with pytest.raises(ValueError, match="no adapter to check"):
        check_steps(RandomForestClassifier(), *three_classes)


def test_too_few_steps_for_three_chunks(regression):
    with pytest.raises(ValueError, match="at least 3 steps, got 2"):
        check_steps(MadeUpBooster(2), *regression, steps=MADE_UP)


def test_lightgbm(three_classes, regression):
    library = pytest.importorskip("lightgbm")

    def count(model):
        return model.booster_.current_iteration()

    quiet = {"verbosity": -1, "random_state": 0, "n_jobs": 2}
    plain = check_steps(library.LGBMClassifier(**quiet), *three_classes,
                        count=count)
    assert plain.predictions_match and plain.steps_match
    assert plain.largest_gap < 1e-6
    regressor = check_steps(library.LGBMRegressor(**quiet), *regression,
                            count=count)
    assert regressor.predictions_match and regressor.steps_match
    sampled = check_steps(
        library.LGBMClassifier(subsample=0.5, subsample_freq=1, **quiet),
        *three_classes, count=count)
    assert sampled.steps_match and not sampled.predictions_match


def test_readme_example(regression, capsys):
    readme = Path(__file__).parents[1].joinpath("README.md").read_text()
    readme = readme.split("## Training in steps")[1]
    code = "\n".join(re.findall(r"```python\n(.*?)```", readme, re.DOTALL))
    X, y = regression
    exec(code, {"OtherBooster": MadeUpBooster, "X": X, "y": y})
    assert "predictions_match=True" in capsys.readouterr().out
