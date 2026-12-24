"""Which rows are for training and which for validation."""

import numpy as np
import pandas as pd
import pytest
from numpy.testing import assert_array_equal
from sklearn.model_selection import (
    GroupShuffleSplit, KFold, LeaveOneGroupOut, PredefinedSplit, ShuffleSplit,
    StratifiedShuffleSplit, TimeSeriesSplit,
)

from rehone.search import _split

N = 40
X = np.arange(N).reshape(-1, 1)
Y = np.arange(N) % 2


def split(validation, X=X, y=Y, groups=None):
    training, held_out = _split(validation, X, y, groups)
    return list(training), list(held_out)


@pytest.mark.parametrize("fraction, rows, held_out", [
    (0.2, 400, 80), (0.2, 11, 3), (0.5, 3, 2), (np.float32(0.2), 10, 2),
    (0.07, 100, 7), (1e-9, 5, 1),  # rounded up, exactly
])
def test_fraction_takes_the_last_rows(fraction, rows, held_out):
    training, validation = split(fraction, np.zeros((rows, 1)), None)
    assert training == list(range(rows - held_out))
    assert validation == list(range(rows - held_out, rows))


@pytest.mark.parametrize("value", [0, 1, 1.0, -0.1, 5, True, float("nan")])
def test_not_a_fraction(value):
    with pytest.raises(ValueError, match="between 0 and 1"):
        split(value)


@pytest.mark.parametrize("validation, side", [
    (0.99, "training"),
    (PredefinedSplit(np.zeros(N)), "training"),
    ([(np.arange(N), [])], "validation"),
    ([(np.zeros(N, bool), np.ones(N, bool))], "training"),
])
def test_empty_side(validation, side):
    with pytest.raises(ValueError, match=f"no {side} rows"):
        split(validation)


@pytest.mark.parametrize("splitter", [
    ShuffleSplit(n_splits=1, random_state=0),
    StratifiedShuffleSplit(n_splits=1, random_state=0),
])
def test_exactly_the_rows_of_a_splitter(splitter):
    [expected] = splitter.split(X, Y)
    for ours, theirs in zip(split(splitter), expected):
        assert_array_equal(ours, theirs)


def test_split_by_date():
    fold = np.where(np.arange(N) >= 30, 0, -1)
    assert split(PredefinedSplit(fold)) == (list(range(30)),
                                            list(range(30, N)))


class Gap:
    """A user's own splitter, without sklearn's `get_n_splits`."""

    def split(self, X, y=None, groups=None):
        yield np.arange(20), np.arange(30, 40)


def test_own_splitter():
    assert split(Gap()) == (list(range(20)), list(range(30, 40)))


def test_groups_stay_together():
    groups = np.arange(N) // 4
    training, validation = split(
        GroupShuffleSplit(n_splits=1, random_state=0), groups=groups)
    assert not set(groups[training]) & set(groups[validation])


def test_group_splitter_without_groups():
    with pytest.raises(ValueError, match="groups"):
        split(GroupShuffleSplit(n_splits=1))


def test_groups_of_the_wrong_length():
    with pytest.raises(ValueError, match="groups has 39 labels for 40 rows"):
        split(GroupShuffleSplit(n_splits=1), groups=np.zeros(39))


def test_groups_with_a_fraction():
    with pytest.raises(ValueError, match="GroupShuffleSplit"):
        split(0.2, groups=np.zeros(N))


def test_index_arrays_are_positions():
    frame = pd.DataFrame({"a": range(N)}, index=range(100, 100 + N))
    pair = [(np.arange(30), np.arange(30, 40))]
    assert split(pair, frame) == (list(range(30)), list(range(30, 40)))
    with pytest.raises(IndexError):
        split([(np.arange(100, 130), np.arange(130, 140))], frame)


@pytest.mark.parametrize("validation, number", [
    (KFold(5), "several"), (TimeSeriesSplit(5), "several"),
    (ShuffleSplit(), "several"), (None, "several"), ([], "none"),
    ([(range(5), range(5, 9))] * 2, "several"),
])
def test_not_exactly_one_split(validation, number):
    with pytest.raises(ValueError, match=f"exactly one split.*{number}"):
        split(validation)


def test_group_splitter_with_several_splits():
    with pytest.raises(ValueError, match="exactly one split"):
        split(LeaveOneGroupOut(), groups=np.arange(N) // 10)
