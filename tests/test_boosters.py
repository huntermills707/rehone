"""LightGBM and XGBoost, as detected."""

import warnings

import numpy as np
import pytest
from numpy.testing import assert_allclose, assert_array_equal
from sklearn.base import BaseEstimator, clone
from sklearn.metrics import get_scorer
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from rehone import StepTrainingWarning
from rehone._steps import detect, train_steps

STOPS = (10, 30)


def lightgbm(kind="LGBMClassifier", **params):
    library = pytest.importorskip("lightgbm")
    return getattr(library, kind)(
        **{"verbosity": -1, "random_state": 0, "n_jobs": 2, **params})


def xgboost(kind="XGBClassifier", **params):
    library = pytest.importorskip("xgboost")
    return getattr(library, kind)(**{"random_state": 0, "n_jobs": 2, **params})


def trees(model):
    """Boosting rounds in a fitted model, counted by its library."""
    if hasattr(model, "booster_"):
        return model.booster_.current_iteration()
    return model.get_booster().num_boosted_rounds()


BOTH = pytest.mark.parametrize("make", [lightgbm, xgboost])


@pytest.fixture(autouse=True)
def unexpected_warnings_fail():
    with warnings.catch_warnings():
        warnings.simplefilter("error", StepTrainingWarning)
        yield


def run(model, data, **options):
    options = {"max_iter": 300, "checkpoints": STOPS, **options}
    return list(train_steps(model, *data, **options))


@BOTH
def test_chunks_match_one_fit(make, three_classes):
    X, y = three_classes
    model = make(n_estimators=60)
    points = run(model, (X[:400], y[:400]))
    assert [p.step for p in points] == [10, 30, 60]
    assert [p.complete for p in points] == [False, False, True]
    assert [trees(p.estimator) for p in points] == [10, 30, 60]
    whole = clone(model).fit(X[:400], y[:400])
    assert_allclose(points[-1].estimator.predict_proba(X[400:]),
                    whole.predict_proba(X[400:]), atol=1e-6)
    assert trees(clone(points[-1].estimator).fit(X, y)) == 60


@BOTH
def test_default_length(make, three_classes):
    assert trees(run(make(), three_classes)[-1].estimator) == 100


@BOTH
@pytest.mark.parametrize("pruning", [True, False])
def test_longer_than_max_iter(make, pruning, three_classes):
    with pytest.warns(StepTrainingWarning, match="max_iter=300") as caught:
        points = run(make(n_estimators=500, max_depth=2), three_classes,
                     enable_pruning=pruning)
    assert len(caught) == 1
    assert [p.step for p in points] == ([10, 30, 300] if pruning else [300])
    assert trees(points[-1].estimator) == 300


@pytest.mark.parametrize("make, params", [
    (xgboost, {"early_stopping_rounds": 5}),
    (lightgbm, {"early_stopping_round": 5}),
    (lightgbm, {"early_stopping_rounds": 5}),
    (lightgbm, {"n_iter_no_change": 5}),
])
def test_early_stopping_is_refused(make, params, three_classes):
    name, = params
    with pytest.raises(ValueError, match=f"{name}=5"):
        train_steps(make(**params), *three_classes, max_iter=5)


@pytest.mark.parametrize("make, params", [
    (xgboost, {"kind": "XGBRFClassifier"}),
    (lightgbm, {"boosting_type": "rf", "subsample": 0.5, "subsample_freq": 1}),
    (lightgbm, {"boosting": "random_forest", "subsample": 0.5,
                "subsample_freq": 1}),
])
def test_random_forests_get_a_plain_fit(make, params, three_classes):
    with pytest.warns(StepTrainingWarning, match="pruning is disabled"):
        point, = run(make(n_estimators=12, **params), three_classes,
                     max_iter=5)
    assert point.step is None
    if make is lightgbm:
        assert trees(point.estimator) == 12


# LightGBM

@pytest.mark.parametrize("alias", [
    "num_iterations", "n_iter", "nrounds", "max_iter", "num_tree",
    "num_round", "num_trees", "num_rounds", "num_iteration",
    "num_boost_round"])
@pytest.mark.filterwarnings("ignore:Found")
def test_length_aliases(alias, three_classes):
    points = run(lightgbm(**{alias: 50}), three_classes)
    assert [trees(p.estimator) for p in points] == [10, 30, 50]
    assert points[-1].estimator.get_params()[alias] == 50


def test_length_aliases_are_all_known():
    pytest.importorskip("lightgbm")
    from lightgbm.basic import _ConfigAliases

    from rehone._lightgbm import LENGTH_ALIASES

    assert (_ConfigAliases.get("num_iterations")
            == {"n_estimators", *LENGTH_ALIASES})


def test_catboost_is_not_taken_for_lightgbm():
    class CatBoostLike(BaseEstimator):
        def __init__(self, n_estimators=None):
            self.n_estimators = n_estimators

        def fit(self, X, y, init_model=None):
            return self

    assert detect(CatBoostLike(), None) is None


@pytest.mark.parametrize("params", [
    {"subsample": 0.6, "subsample_freq": 1},
    {"bagging_fraction": 0.6, "bagging_freq": 1},
    {"colsample_bytree": 0.6},
    {"feature_fraction": 0.6},
    {"colsample_bynode": 0.6},
    {"extra_trees": True},
    {"data_sample_strategy": "goss"},
    {"boosting_type": "goss"},
    {"boosting_type": "dart"},
    {"use_quantized_grad": True},
])
def test_random_draws_warn_once(params, three_classes):
    with pytest.warns(StepTrainingWarning, match="random draws") as caught:
        run(lightgbm(n_estimators=40, **params), three_classes)
    assert len([w for w in caught
                if w.category is StepTrainingWarning]) == 1


@pytest.mark.parametrize("params, options", [
    ({}, {}),
    ({"subsample": 0.6}, {}),
    ({"subsample_freq": 1}, {}),
    ({"use_quantized_grad": True, "stochastic_rounding": False}, {}),
    ({"colsample_bytree": 0.6}, {"checkpoints": ()}),
    ({"colsample_bytree": 0.6}, {"enable_pruning": False}),
])
def test_no_warning_about_random_draws(params, options, three_classes):
    run(lightgbm(n_estimators=40, **params), three_classes, **options)


def test_sampled_model_is_reproducible(three_classes):
    model = lightgbm(n_estimators=40, subsample=0.6, subsample_freq=1,
                     colsample_bytree=0.6)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", StepTrainingWarning)
        first, second = (run(model, three_classes)[-1].estimator
                         for _ in range(2))
    X = three_classes[0]
    assert_array_equal(first.predict_proba(X), second.predict_proba(X))


# Scoring

@BOTH
@pytest.mark.parametrize("in_pipeline", [False, True])
def test_checkpoints_work_with_scorers(make, in_pipeline, three_classes):
    X, y = three_classes
    model = make(n_estimators=60)
    if in_pipeline:
        model = make_pipeline(StandardScaler(), model)
    count = 0
    for point in train_steps(model, X[:400], y[:400], max_iter=300,
                             checkpoints=STOPS):
        count += 1
        for name in ("accuracy", "roc_auc_ovr", "neg_log_loss"):
            assert np.isfinite(get_scorer(name)(point.estimator, X[400:],
                                                y[400:]))
    assert count == 3
