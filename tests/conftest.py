import pytest
from sklearn.datasets import make_classification, make_regression
from toys import CountingScaler, MadeUpBooster


@pytest.fixture(autouse=True)
def empty_logs():
    MadeUpBooster.log.clear()
    CountingScaler.log.clear()


@pytest.fixture(scope="session")
def regression():
    return make_regression(200, 5, noise=5, random_state=0)


@pytest.fixture(scope="session")
def three_classes():
    """600 rows, 3 classes."""
    return make_classification(600, 10, n_informative=6, n_classes=3,
                               random_state=0)
