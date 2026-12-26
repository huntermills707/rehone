"""How skorch nets train in steps, without Ray."""

import subprocess
import sys
import warnings

import numpy as np
import pytest
from numpy.testing import assert_allclose
from sklearn.base import clone
from sklearn.multiclass import OneVsRestClassifier
from sklearn.multioutput import MultiOutputRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from rehone import StepTrainingWarning, check_steps
from rehone._skorch import Epochs
from rehone._steps import detect, train_steps

pytest.importorskip("skorch")
from skorch import NeuralNetRegressor
from skorch.callbacks import Checkpoint, EarlyStopping, LRScheduler
from skorch.dataset import ValidSplit
from toy_nets import Decay, Net, OwnFit, SeenLength, StopAfter, epochs, net

STOPS = (4, 8)


@pytest.fixture(autouse=True)
def unexpected_warnings_fail(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)  # `Checkpoint` writes there
    with warnings.catch_warnings():
        warnings.simplefilter("error", StepTrainingWarning)
        yield


@pytest.fixture(scope="module")
def data():
    random = np.random.default_rng(0)
    X = random.normal(size=(300, 10)).astype(np.float32)
    noise = random.normal(size=300)
    return X, (X[:, 0] - X[:, 1] + noise > 0).astype(np.int64)


def run(model, data, **options):
    options = {"max_iter": 300, "checkpoints": STOPS, **options}
    return list(train_steps(model, *data, **options))


def scheduler(policy, **params):
    return [("schedule", LRScheduler(policy, **params))]


# One call per test, as an instance of a module or a callback has a state
SAME = {
    "plain": lambda: net(),
    "step": lambda: net(callbacks=scheduler("StepLR", step_size=3, gamma=0.3)),
    "plateau": lambda: net(callbacks=scheduler(
        "ReduceLROnPlateau", monitor="train_loss", patience=2, factor=0.3,
        threshold=0.1)),
    "best epoch": lambda: net(
        lr=2.0, train_split=ValidSplit(5, stratified=True),
        callbacks=[Checkpoint(load_best=True)]),
    "max_epochs": lambda: net(callbacks=[Decay()]),
    "instance": lambda: net(Net()),
    "momentum": lambda: net(optimizer__momentum=0.9),
}


@pytest.mark.parametrize("name", SAME)
def test_chunks_match_one_fit(name, data):
    X, _ = data
    points = run(SAME[name](), data)
    assert [p.step for p in points] == [4, 8, 12]
    assert [p.complete for p in points] == [False, False, True]
    chunked, whole = points[-1].estimator, SAME[name]().fit(*data)
    assert epochs(chunked) == epochs(whole)
    assert chunked.max_epochs == 12
    assert_allclose(chunked.predict_proba(X), whole.predict_proba(X), atol=1e-6)
    if name == "plateau":  # it did something
        rates = chunked.history[:, "event_lr"]
        assert rates[0] != rates[-1]
    # The best epoch comes back with its history
    assert (epochs(whole) == 12) == (name != "best epoch")


def test_checkpoints_are_scored_on_the_way(data):
    scores = [point.estimator.score(*data) for point in
              train_steps(net(lr=0.5), *data, max_iter=300, checkpoints=(1,))]
    assert scores[0] < scores[1]


def test_check_steps(data):
    check = check_steps(net(), *data, count=epochs)
    assert check.predictions_match and check.steps_match


@pytest.mark.parametrize("pruning", [True, False])
def test_longer_than_max_iter(pruning, data):
    with pytest.warns(StepTrainingWarning, match="max_iter=10") as caught:
        points = run(net(max_epochs=50), data, max_iter=10,
                     enable_pruning=pruning)
    assert len(caught) == 1
    assert [p.step for p in points] == ([4, 8, 10] if pruning else [10])
    fitted = points[-1].estimator
    assert epochs(fitted) == 10
    assert epochs(clone(fitted).fit(*data)) == 10


def test_callbacks_see_the_nets_own_length(data):
    with pytest.warns(StepTrainingWarning, match="max_iter=10"):
        points = run(net(callbacks=[SeenLength()]), data, max_iter=10)
    fitted = points[-1].estimator
    assert dict(fitted.callbacks_)["SeenLength"].seen_ == {12}
    assert fitted.max_epochs == 10


def test_a_clone_trains_as_long(data):
    fitted = run(net(), data)[-1].estimator
    assert epochs(clone(fitted).fit(*data)) == 12


def test_the_callers_net_stays_unfitted(data):
    model = net()
    run(model, data)
    assert not model.initialized_ and model.max_epochs == 12
    model.fit(*data)  # one that is fitted is trained from the start
    assert epochs(run(model, data)[-1].estimator) == 12


def test_pipeline(data):
    pipeline = make_pipeline(StandardScaler(), net())
    points = run(pipeline, data)
    assert [p.step for p in points] == [4, 8, 12]
    assert_allclose(points[-1].estimator.predict_proba(data[0]),
                    clone(pipeline).fit(*data).predict_proba(data[0]),
                    atol=1e-6)


def test_explicit_steps_win(data):
    class Whole:
        def full_length(self, model):
            return 3

        def fit_to(self, model, previous, done, step, X, y):
            return clone(model).set_params(max_epochs=step).fit(X, y)

    point, = run(net(callbacks=[EarlyStopping(monitor="train_loss")]), data,
                 steps=Whole())
    assert epochs(point.estimator) == point.step == 3


def test_net_with_its_own_fit(data):
    with pytest.warns(StepTrainingWarning, match="OwnFit can't train in steps"):
        point, = run(OwnFit(Net, max_epochs=5, train_split=None, verbose=0),
                     data)
    assert point.estimator.scale_ == 100
    assert (point.step, epochs(point.estimator)) == (None, 5)


@pytest.mark.parametrize("name", ["partial_fit", "fit_loop"])
def test_net_with_another_own_method(name, data):
    kind = type(net())
    own = type("Own", (kind,), {
        name: lambda self, *args, **more: getattr(kind, name)(
            self, *args, **more)})
    model = own(Net, max_epochs=2, train_split=None, verbose=0)
    assert detect(model, data[1]) is None
    assert isinstance(detect(net(), data[1]), Epochs)


def test_nets_inside_other_models_get_a_plain_fit(data):
    X, y = data
    several = np.column_stack([y, 1 - y]).astype(np.float32)
    regressor = NeuralNetRegressor(
        Net, module__classes=1, max_epochs=3, train_split=None, verbose=0)

    class Column(type(regressor)):  # sklearn passes one column at a time
        def fit(self, X, y):
            return super().fit(X, y.reshape(-1, 1))

    regressor = Column(**regressor.get_params())
    for model, target in [(OneVsRestClassifier(net(max_epochs=3)), y),
                          (MultiOutputRegressor(regressor), several)]:
        with pytest.warns(StepTrainingWarning, match="can't train in steps"):
            point, = run(model, (X, target))
        assert all(epochs(one) == 3 for one in point.estimator.estimators_)


# Early stopping

@pytest.mark.parametrize("callbacks", [
    [EarlyStopping()], [EarlyStopping], [("es", EarlyStopping())],
    [Decay(), ("es", EarlyStopping)],
    [type("Mine", (EarlyStopping,), {})()],
])
@pytest.mark.parametrize("pruning", [True, False])
def test_early_stopping_is_refused(callbacks, pruning, data):
    with pytest.raises(ValueError, match="EarlyStopping.*max_iter"):
        train_steps(net(callbacks=callbacks), *data, max_iter=5,
                    enable_pruning=pruning)


@pytest.mark.parametrize("callbacks, names", [
    ([("es", EarlyStopping(patience=1))], ["es"]),
    ([EarlyStopping(patience=1)], ["EarlyStopping"]),
    ([EarlyStopping(patience=1), EarlyStopping],
     ["EarlyStopping_1", "EarlyStopping_2"]),
])
def test_early_stopping_turned_off(callbacks, names, data):
    off = {f"callbacks__{name}": None for name in names}
    fitted = run(net(callbacks=callbacks, **off), data)[-1].estimator
    assert epochs(fitted) == 12
    off.popitem()
    with pytest.raises(ValueError, match=f"callbacks__{names[-1]}=None"):
        train_steps(net(callbacks=callbacks, **off), *data, max_iter=5)


@pytest.mark.parametrize("callbacks", [None, [], "disable", [Decay()]])
def test_no_early_stopping(callbacks, data):
    run(net(callbacks=callbacks), data)


def test_another_callback_that_stops_the_net(data):
    points = train_steps(net(callbacks=[StopAfter(6)]), *data, max_iter=300,
                         checkpoints=STOPS)
    assert next(points).step == 4
    with pytest.raises(RuntimeError, match="callback.*stopped Neural"):
        next(points)


def test_detection_imports_no_skorch():
    code = ("import sys; import numpy as np; import rehone; "
            "from rehone._steps import train_steps; "
            "from sklearn.linear_model import SGDClassifier; "
            "list(train_steps(SGDClassifier(), np.eye(4), [0, 1, 0, 1], "
            "max_iter=2)); "
            "sys.exit('skorch' in sys.modules or 'torch' in sys.modules)")
    subprocess.run([sys.executable, "-c", code], check=True)
