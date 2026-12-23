"""Pipelines with an imbalanced-learn sampler."""

import numpy as np
import pytest
from numpy.testing import assert_allclose
from sklearn.base import clone
from sklearn.preprocessing import StandardScaler
from toys import MadeUpBooster

from rehone import Resume
from rehone._steps import train_steps

pytest.importorskip("imblearn")
from imblearn.pipeline import Pipeline  # noqa: E402
from imblearn.under_sampling import RandomUnderSampler  # noqa: E402


@pytest.fixture
def imbalanced(three_classes):
    X, y = three_classes
    keep = (y != 0) | (np.arange(len(y)) % 5 == 0)
    return X[keep], (y[keep] == 0).astype(int)


@pytest.mark.parametrize("stages", [["scale", "sample"], ["sample", "scale"]])
def test_matches_the_pipelines_own_fit(imbalanced, stages):
    X, y = imbalanced
    made = {"scale": StandardScaler(),
            "sample": RandomUnderSampler(random_state=0)}
    pipeline = Pipeline([(s, made[s]) for s in stages]
                        + [("model", MadeUpBooster(30))])
    points = list(train_steps(pipeline, X, y, max_iter=300,
                              checkpoints=(10, 20),
                              steps=Resume("rounds", "previous")))
    assert [p.step for p in points] == [10, 20, 30]
    for point in points:
        assert type(point.estimator) is Pipeline
        assert point.estimator.predict(X).shape == (len(X),)
    last = points[-1].estimator
    assert last[-1].trees_[0].tree_.n_node_samples[0] == 2 * y.sum() < len(y)
    assert_allclose(last.predict(X), clone(pipeline).fit(X, y).predict(X))
