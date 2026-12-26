import warnings

import numpy as np
import pytest
from numpy.testing import assert_allclose, assert_array_equal
from sklearn.base import clone
from sklearn.ensemble import RandomForestClassifier
from sklearn.exceptions import NotFittedError
from sklearn.linear_model import SGDClassifier
from sklearn.metrics import get_scorer
from sklearn.multiclass import OneVsRestClassifier
from sklearn.multioutput import MultiOutputClassifier
from sklearn.naive_bayes import GaussianNB
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.utils.validation import check_is_fitted
from toys import CountingScaler, MadeUpBooster, ManyEpochs, OwnAdapter

import rehone
from rehone import Resume, StepTrainingWarning
from rehone._steps import train_steps

MADE_UP = Resume(length="rounds", argument="previous")


@pytest.fixture(autouse=True)
def unexpected_warnings_fail():
    with warnings.catch_warnings():
        warnings.simplefilter("error", StepTrainingWarning)
        yield


def run(model, data, **options):
    options = {"max_iter": 300, **options}
    return list(train_steps(model, *data, **options))


def made_up(data, rounds=60, **options):
    return run(MadeUpBooster(rounds), data, **{"steps": MADE_UP, **options})


# Resume

def test_chunks_match_one_fit(regression):
    points = made_up(regression, checkpoints=(10, 30))
    assert [p.step for p in points] == [10, 30, 60]
    assert [p.complete for p in points] == [False, False, True]
    assert MadeUpBooster.log == [10, 20, 30]
    whole = MadeUpBooster(60).fit(*regression)
    X = regression[0]
    assert_allclose(points[-1].estimator.predict(X), whole.predict(X))


def test_clone_of_a_checkpoint_has_the_full_length(regression):
    points = made_up(regression, checkpoints=(10, 30))
    assert [p.estimator.rounds for p in points] == [10, 30, 60]
    assert len(clone(points[-1].estimator).fit(*regression).trees_) == 60


def test_unset_length(regression):
    default = Resume("rounds", "previous", default_length=100)
    assert made_up(regression, None, steps=default)[-1].step == 100
    assert made_up(regression, None, max_iter=20)[-1].step == 20


@pytest.mark.parametrize("steps, missing", [
    (Resume("trees", "previous"), "trees"),
    (Resume("rounds", "earlier"), "earlier"),
])
def test_wrong_name(regression, steps, missing):
    with pytest.raises(ValueError, match=missing):
        train_steps(MadeUpBooster(), *regression, max_iter=5, steps=steps)
    assert MadeUpBooster.log == []


# Checkpoints and full length

def test_stopping_early_trains_no_further(regression):
    for point in train_steps(MadeUpBooster(60), *regression, max_iter=300,
                             checkpoints=(10, 30), steps=MADE_UP):
        assert point.step == 10
        break
    assert MadeUpBooster.log == [10]


def test_nothing_is_trained_before_iterating(regression):
    train_steps(MadeUpBooster(), *regression, max_iter=300, steps=MADE_UP)
    assert MadeUpBooster.log == []


def test_checkpoints_past_full_length_order_and_duplicates(regression):
    points = made_up(regression, 100, checkpoints=(200, 100, 30, 30))
    assert [p.step for p in points] == [30, 100]
    points = made_up(regression, 100, checkpoints=iter([50, 20]))
    assert [p.step for p in points] == [20, 50, 100]


@pytest.mark.parametrize("options, message", [
    ({"max_iter": 0}, "max_iter .* 0"),
    ({"max_iter": 5, "checkpoints": (3, -2)}, "checkpoint .* -2"),
])
def test_invalid_numbers(regression, options, message):
    with pytest.raises(ValueError, match=message):
        train_steps(MadeUpBooster(), *regression, steps=MADE_UP, **options)


def test_model_shorter_than_max_iter(regression):
    assert [p.step for p in made_up(regression, 100)] == [100]


@pytest.mark.parametrize("pruning", [True, False])
def test_model_longer_than_max_iter(regression, pruning):
    with pytest.warns(StepTrainingWarning, match="max_iter=30") as caught:
        points = made_up(regression, 50, max_iter=30, checkpoints=(10,),
                         enable_pruning=pruning)
    assert len(caught) == 1
    assert (points[-1].step, points[-1].complete) == (30, True)
    assert len(points[-1].estimator.trees_) == 30
    assert MadeUpBooster.log == ([10, 20] if pruning else [30])


def test_own_adapter_object(regression):
    points = run(MadeUpBooster(), regression, steps=OwnAdapter(40),
                 checkpoints=(10,))
    assert points[-1].estimator.calls == [(0, 10), (10, 40)]
    points = run(MadeUpBooster(), regression, steps=OwnAdapter(), max_iter=7)
    assert points[-1].estimator.calls == [(0, 7)]


def test_filtering_warnings(regression):
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("ignore", StepTrainingWarning)
        made_up(regression, 50, max_iter=30)
    assert caught == []


# partial_fit and plain fit

def test_partial_fit_with_text_labels(three_classes):
    X, y = three_classes
    order = np.argsort(y, kind="stable")
    X, y = X[order], np.array(["a", "b", "c"])[y[order]]
    steps = []
    for point in train_steps(SGDClassifier(random_state=0), X, y, max_iter=20,
                             checkpoints=(1, 5)):
        steps.append(point.step)
        assert list(point.estimator.classes_) == ["a", "b", "c"]
        assert set(point.estimator.predict(X)) == {"a", "b", "c"}
    assert steps == [1, 5, 20]
    assert point.estimator.t_ == 20 * len(X) + 1


def test_partial_fit_twice_gives_the_same_model(three_classes):
    model = SGDClassifier(random_state=0)
    first, second = (run(model, three_classes, max_iter=5, checkpoints=(2,))
                     for _ in range(2))
    assert_array_equal(first[-1].estimator.coef_, second[-1].estimator.coef_)
    with pytest.raises(NotFittedError):
        check_is_fitted(model)


def test_partial_fit_model_with_pruning_off(three_classes):
    model = SGDClassifier(random_state=0)
    point, = run(model, three_classes, enable_pruning=False, checkpoints=(2,))
    own = clone(model).fit(*three_classes)
    assert_array_equal(point.estimator.coef_, own.coef_)
    assert (point.step, point.complete) == (None, True)


def test_explicit_adapter_wins_over_partial_fit(three_classes):
    class Whole:
        def full_length(self, model):
            return 3

        def fit_to(self, model, previous, done, step, X, y):
            return RandomForestClassifier(step).fit(X, y)

    point, = run(SGDClassifier(), three_classes, steps=Whole(),
                 enable_pruning=False)
    assert isinstance(point.estimator, RandomForestClassifier)
    assert point.step == 3


def test_random_forest_gets_a_plain_fit(three_classes):
    model = RandomForestClassifier(20, random_state=0)
    with pytest.warns(StepTrainingWarning, match="pruning is disabled.*"
                      "max_iter has no effect") as caught:
        point, = run(model, three_classes, max_iter=5, checkpoints=(2,))
    assert len(caught) == 1
    assert len(point.estimator.estimators_) == 20
    assert (point.step, point.complete) == (None, True)
    assert not hasattr(model, "estimators_")
    run(model, three_classes, enable_pruning=False)  # no warning


def test_partial_fit_that_trains_many_epochs_is_not_used(regression):
    with pytest.warns(StepTrainingWarning, match="ManyEpochs"):
        point, = run(ManyEpochs(), regression)
    assert point.estimator.fitted_with_ == "fit"


def test_balanced_class_weight_gets_a_plain_fit(three_classes):
    model = SGDClassifier(class_weight="balanced", random_state=0)
    with pytest.warns(StepTrainingWarning, match="SGDClassifier"):
        point, = run(model, three_classes)
    assert_array_equal(point.estimator.coef_,
                       clone(model).fit(*three_classes).coef_)


def several_columns(three_classes):
    X, y = three_classes
    return X, np.column_stack([y == 0, y == 1, y == 2]).astype(int)


@pytest.mark.parametrize("model", [
    MultiOutputClassifier(SGDClassifier(random_state=0)),
    OneVsRestClassifier(SGDClassifier(random_state=0)),
])
def test_classifier_with_several_outputs_gets_a_plain_fit(model,
                                                          three_classes):
    X, y = several_columns(three_classes)
    with pytest.warns(StepTrainingWarning, match="can't train in steps"):
        point, = run(model, (X, y))
    assert point.step is None
    assert point.estimator.predict(X).shape == y.shape
    with pytest.raises(ValueError, match="no adapter to check"):
        rehone.check_steps(model, X, y)


def test_mlp_with_several_outputs_trains_in_steps(three_classes):
    X, y = several_columns(three_classes)
    scores, points = [], []
    for point in train_steps(MLPClassifier((20,), random_state=0), X, y,
                             max_iter=60, checkpoints=(1, 10)):
        assert point.estimator.predict(X).shape == y.shape
        for scoring in ("f1_macro", "accuracy", "roc_auc"):
            assert 0 <= get_scorer(scoring)(point.estimator, X, y) <= 1
        scores.append(get_scorer("f1_macro")(point.estimator, X, y))
        points.append(point.step)
    assert points == [1, 10, 60]
    assert scores[0] < scores[-1] and scores[-1] > 0.6


# Early stopping

def test_early_stopping_is_refused(three_classes, regression):
    with pytest.raises(ValueError, match="early_stopping=True.*max_iter"):
        train_steps(SGDClassifier(early_stopping=True), *three_classes,
                    max_iter=5)
    with pytest.raises(ValueError, match="early_stopping=5"):
        train_steps(MadeUpBooster(early_stopping=5), *regression, max_iter=5,
                    steps=MADE_UP, enable_pruning=False)


@pytest.mark.parametrize("off", [None, False, 0, -1])
def test_early_stopping_that_is_off(regression, off):
    points = run(MadeUpBooster(5, early_stopping=off), regression,
                 steps=MADE_UP)
    assert points[-1].step == 5


def test_early_stopping_is_kept_by_a_plain_fit(three_classes):
    model = SGDClassifier(early_stopping=True, random_state=0)
    point, = run(model, three_classes, enable_pruning=False)
    assert_array_equal(point.estimator.coef_,
                       clone(model).fit(*three_classes).coef_)


def test_own_adapter_may_stop_early(regression):
    run(MadeUpBooster(early_stopping=5), regression, steps=OwnAdapter(5))


def test_own_adapter_cannot_change_the_callers_model(regression):
    class Careless(OwnAdapter):
        def fit_to(self, model, previous, done, step, X, y):
            return model.set_params(rounds=step - done).fit(X, y, previous)

    model = MadeUpBooster(60)
    run(model, regression, steps=Careless(60), checkpoints=(10,))
    assert model.rounds == 60
    assert not hasattr(model, "trees_")


# Pipelines

def test_earlier_stages_are_fitted_once(regression):
    X, y = regression
    pipeline = make_pipeline(CountingScaler(), MadeUpBooster(30))
    points = run(pipeline, (X[:150], y[:150]), steps=MADE_UP,
                 checkpoints=(10, 20))
    assert CountingScaler.log == [150]
    whole = clone(pipeline).fit(X[:150], y[:150])
    assert_allclose(points[-1].estimator.predict(X[150:]),
                    whole.predict(X[150:]))
    # Earlier checkpoints are pipelines of their own
    assert [len(p.estimator[-1].trees_) for p in points] == [10, 20, 30]
    assert all(type(p.estimator) is Pipeline for p in points)


def test_caller_pipeline_stays_unfitted(regression):
    pipeline = make_pipeline(CountingScaler(), MadeUpBooster(30))
    before = str(pipeline.get_params())
    _, second = (run(pipeline, regression, steps=MADE_UP, checkpoints=(9,))
                     for _ in range(2))
    assert str(pipeline.get_params()) == before
    assert not hasattr(pipeline[0], "mean_")
    assert not hasattr(pipeline[-1], "trees_")
    assert len(second[-1].estimator[-1].trees_) == 30


@pytest.mark.parametrize("before", [[], ["passthrough"]])
def test_pipeline_without_real_earlier_stages(regression, before):
    pipeline = make_pipeline(*before, MadeUpBooster(20))
    points = run(pipeline, regression, steps=MADE_UP, checkpoints=(5,))
    X = regression[0]
    assert_allclose(points[-1].estimator.predict(X),
                    MadeUpBooster(20).fit(*regression).predict(X))


def test_pipeline_ending_in_passthrough(regression):
    pipeline = make_pipeline(CountingScaler(), "passthrough")
    point, = run(pipeline, regression, enable_pruning=False)
    assert point.step is None


def test_pipeline_memory_is_used(regression, tmp_path):
    pipeline = make_pipeline(CountingScaler(), MadeUpBooster(5),
                             memory=str(tmp_path))
    for _ in range(2):
        points = run(pipeline, regression, steps=MADE_UP)
        points[-1].estimator.predict(regression[0])
    assert CountingScaler.log == [200]


def test_pipeline_with_partial_fit(three_classes):
    pipeline = make_pipeline(StandardScaler(), GaussianNB())
    points = run(pipeline, three_classes, max_iter=4, checkpoints=(2,))
    assert [p.step for p in points] == [2, 4]
    assert points[-1].estimator.score(*three_classes) > 0.5


def test_pipeline_whose_model_gets_a_plain_fit(three_classes):
    pipeline = make_pipeline(CountingScaler(), RandomForestClassifier(5))
    with pytest.warns(StepTrainingWarning, match="RandomForestClassifier"):
        point, = run(pipeline, three_classes)
    assert point.step is None
    assert point.estimator.predict(three_classes[0]).shape == (600,)


# Public names

def test_public_names():
    assert set(rehone.__all__) == {
        "CVSearch", "HoldoutSearch", "MLflowConfig", "RayConfig", "Resume",
        "StepTrainingWarning", "check_steps", "find_sessions"}
    assert not hasattr(rehone, "train_steps")
